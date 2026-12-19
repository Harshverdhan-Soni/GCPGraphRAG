"""
research/baseline_pipeline.py — the 4 systems compared in
GCP-GraphRAG_Experimental_Design.md Section 3:

  1. naive_rag        Dense retrieval (bi-encoder) + flat Top-K, no graph at all.
  2. dense_rag         naive_rag + MMR (diversity-aware) re-ranking — an explicitly
                       simplified stand-in for a stronger late-interaction retriever
                       (e.g. ColBERT); labelled as such per the design doc's
                       instruction to disclose simplifications honestly.
  3. vanilla_graphrag  Evidence graph + GAT importance propagation, but evidence
                       selection is plain Top-K by importance score — no GCP
                       knapsack objective. Isolates the graph/GAT's own
                       contribution from the pruning objective's (RQ3).
  4. gcp_graphrag      The full proposed pipeline (graph + GAT + GCP pruning) —
                       identical to pipeline.GCPGraphRAGPipeline.

All four baselines share one embedder/retriever pass per query (encode once,
retrieve once) so comparisons are controlled: only the evidence-selection
stage differs between them, isolating RQ1/RQ2/RQ3 rather than confounding
them with retrieval differences.
"""
import re
import time
import logging

import numpy as np

from config.settings import PipelineConfig
from retrieval.embedder import MultimodalEmbedder
from retrieval.indexer import FAISSIndexer
from retrieval.retriever import CandidateRetriever
from graph.builder import EvidenceGraphBuilder
from graph.gat import GraphAttentionNetwork
from core.gcp import GraphContextPruner
from generation.generator import MultilingualGenerator

logger = logging.getLogger(__name__)

BASELINES = ["naive_rag", "dense_rag", "vanilla_graphrag", "gcp_graphrag"]

BASELINE_LABELS = {
    "naive_rag":        "Naive RAG (flat dense Top-K)",
    "dense_rag":        "Dense RAG + MMR re-rank (simplified stronger-retriever stand-in)",
    "vanilla_graphrag": "Vanilla GraphRAG (graph + GAT, no GCP pruning)",
    "gcp_graphrag":     "GCP-GraphRAG (proposed, full pipeline)",
}


def _token_count(content, modality) -> int:
    """Mirrors core.gcp.GraphContextPruner._token_count so all baselines are
    scored against an identical token-cost model — required for a fair
    token-budget comparison (Section 4, 'Context efficiency')."""
    if modality == "text":
        return max(1, len(re.split(r"\s+", str(content).strip())))
    return 256 if modality == "image" else 128


class ResearchPipeline:
    """Builds shared retrieval components once; can then run any of the 4
    baselines against the same retrieved candidate pool for a given query."""

    def __init__(self, config: PipelineConfig):
        self.config        = config
        self.embedder      = MultimodalEmbedder(config)
        self.indexer       = FAISSIndexer(config)
        self.retriever     = CandidateRetriever(self.indexer, config)
        self.graph_builder = EvidenceGraphBuilder(config)
        self.gat           = GraphAttentionNetwork(config)
        self.pruner        = GraphContextPruner(config)
        self.generator     = MultilingualGenerator(config)
        self.generator.answer_style = "short"   # benchmark mode: short-span answers (see generation/generator.py)

    # ── Setup ────────────────────────────────────────────────────────────
    def index_corpus(self, documents: list) -> None:
        embeddings, metadata = self.embedder.encode_corpus(documents)
        self.indexer.build(embeddings, metadata)

    def index_corpus_from_matrix(self, meta: list, embeddings: np.ndarray) -> None:
        """Index pre-computed embeddings (e.g. loaded from corpus/data/) —
        avoids re-encoding the whole corpus for every baseline/seed."""
        self.indexer.build(embeddings, meta)

    def set_seed(self, seed: int) -> None:
        """Reseed the (frozen, randomly-initialised) GAT — see the open
        protocol question in GCP-GraphRAG_Experimental_Design.md Sec.
        'Open Questions': the current GAT uses a fixed random init rather
        than learned weights, so seed variance measures init sensitivity,
        which is exactly what Section 6 asks to report over >=3 seeds."""
        self.config.seed = seed
        self.gat.config  = self.config
        self.gat._W      = None  # force lazy re-init on next propagate()

    def compute_token_budget(self, query: str) -> int:
        tq = len(query.split())
        return self.config.model.context_length - tq - self.config.model.system_prompt_tokens

    # ── Shared retrieval stage ───────────────────────────────────────────
    def encode_and_retrieve(self, query: str, lang: str = "en", top_k: int = None):
        top_k = top_k or self.config.retrieval.top_k
        q_emb = self.embedder.encode_query(query, lang=lang)
        candidates = self.retriever.retrieve(q_emb, top_k=top_k)
        return q_emb, candidates

    # ── Per-baseline evidence selection + generation ─────────────────────
    def run_baseline(self, baseline: str, query: str, q_emb, candidates: list,
                      lang: str = "en", token_budget: int = None) -> dict:
        if baseline not in BASELINES:
            raise ValueError(f"Unknown baseline '{baseline}'. Choose from {BASELINES}")

        token_budget = token_budget or self.compute_token_budget(query)
        t0 = time.perf_counter()

        if baseline in ("naive_rag", "dense_rag"):
            evidence, token_stats, graph_stats = self._run_flat(baseline, candidates, q_emb, token_budget)
        else:
            evidence, token_stats, graph_stats = self._run_graph(baseline, candidates, q_emb, token_budget)

        response = self.generator.generate(query=query, evidence=evidence, lang=lang)

        # Retrieval ranking (pre-pruning) — used for Recall@k / MRR, which
        # measure the retriever+reranker, not the post-selection evidence set.
        ranked_candidates = sorted(candidates, key=lambda c: c.get("score", 0.0), reverse=True) \
            if baseline != "dense_rag" else [c for _, c in self._mmr_rerank(candidates, q_emb)]
        retrieved_sources = [c.get("source", "") for c in ranked_candidates]

        return {
            "baseline":         baseline,
            "response":         response,
            "pruned_evidence":  evidence,
            "graph_stats":      graph_stats,
            "token_stats":      token_stats,
            "retrieved_sources": retrieved_sources,
            "latency_ms":       (time.perf_counter() - t0) * 1000,
        }

    def run_all(self, baselines: list, query: str, lang: str = "en",
                top_k: int = None, token_budget: int = None) -> dict:
        """Encode + retrieve once, then run every requested baseline against
        the identical candidate pool. Returns {baseline: result_dict}."""
        q_emb, candidates = self.encode_and_retrieve(query, lang=lang, top_k=top_k)
        budget = token_budget or self.compute_token_budget(query)
        return {
            b: self.run_baseline(b, query, q_emb, candidates, lang=lang, token_budget=budget)
            for b in baselines
        }

    # ── Flat (no-graph) baselines: naive_rag, dense_rag ──────────────────
    def _run_flat(self, baseline, candidates, q_emb, token_budget):
        if not candidates:
            empty_stats = {"tokens_used": 0, "token_budget": token_budget, "total_tokens_raw": 0,
                            "reduction_ratio": 0.0, "num_selected": 0, "num_candidates": 0,
                            "redundancy_ratio": 0.0}
            return [], empty_stats, {"num_nodes": 0, "num_edges": 0, "density": 0.0}

        if baseline == "dense_rag":
            ranked = self._mmr_rerank(candidates, q_emb, lambda_diversity=0.5)
        else:
            ranked = sorted(enumerate(candidates), key=lambda x: x[1].get("score", 0.0), reverse=True)

        selected = []
        tokens_used = 0
        total_raw = sum(_token_count(c.get("content", ""), c.get("modality", "text")) for c in candidates)
        for idx, c in ranked:
            cost = _token_count(c.get("content", ""), c.get("modality", "text"))
            if tokens_used + cost <= token_budget:
                selected.append((idx, c))
                tokens_used += cost

        evidence = [{
            "id": idx,
            "content": c.get("content", ""),
            "modality": c.get("modality", "text"),
            "lang": c.get("lang", "en"),
            "source": c.get("source", f"doc_{idx}"),
            "provenance_score": c.get("provenance_score", 1.0),
            "retrieval_score": c.get("score", 0.0),
            "importance_score": c.get("score", 0.0),  # no GAT in these baselines
        } for idx, c in selected]

        token_stats = {
            "token_budget": token_budget, "tokens_used": tokens_used,
            "total_tokens_raw": total_raw,
            "reduction_ratio": 1 - tokens_used / max(total_raw, 1),
            "num_selected": len(selected), "num_candidates": len(candidates),
            "redundancy_ratio": 1 - len(selected) / max(len(candidates), 1),
        }
        graph_stats = {"num_nodes": len(candidates), "num_edges": 0, "density": 0.0}
        return evidence, token_stats, graph_stats

    def _mmr_rerank(self, candidates, q_emb, lambda_diversity=0.5):
        """Maximal Marginal Relevance re-ranking — a simplified, explicitly
        labelled stand-in for a stronger (e.g. ColBERT-style late-interaction)
        flat retriever. See Experimental Design Sec.3, baseline #2."""
        if not candidates:
            return []
        embs = []
        for c in candidates:
            e = c.get("embedding")
            embs.append(np.asarray(e, dtype=np.float32) if e is not None else np.zeros_like(q_emb))
        sims_to_query = [float(np.dot(embs[i], q_emb)) for i in range(len(candidates))]

        selected_idx, remaining = [], list(range(len(candidates)))
        while remaining:
            if not selected_idx:
                best = max(remaining, key=lambda i: sims_to_query[i])
            else:
                def mmr_score(i):
                    max_sim = max(float(np.dot(embs[i], embs[j])) for j in selected_idx)
                    return lambda_diversity * sims_to_query[i] - (1 - lambda_diversity) * max_sim
                best = max(remaining, key=mmr_score)
            selected_idx.append(best)
            remaining.remove(best)
        return [(i, candidates[i]) for i in selected_idx]

    # ── Graph-based baselines: vanilla_graphrag, gcp_graphrag ────────────
    def _run_graph(self, baseline, candidates, q_emb, token_budget):
        graph = self.graph_builder.build(candidates, q_emb)
        importance = self.gat.propagate(graph, q_emb)
        importance = self._apply_importance_mode(graph, importance)

        if baseline == "gcp_graphrag":
            evidence, token_stats = self.pruner.prune(graph, importance, token_budget)
        else:  # vanilla_graphrag
            evidence, token_stats = self._topk_prune(graph, importance, token_budget)

        graph_stats = {"num_nodes": graph.num_nodes, "num_edges": graph.num_edges, "density": graph.density}
        return evidence, token_stats, graph_stats

    def _apply_importance_mode(self, graph, importance):
        """Diagnostic switch (env IMPORTANCE_MODE): 'propagated' (default, paper),
        'retrieval' (raw retrieval score), or 'mix:<lam>' = (1-lam)*retrieval + lam*propagated,
        both min-max normalised per query."""
        import os
        mode = os.environ.get("IMPORTANCE_MODE", "propagated")
        if mode == "propagated" or not graph.nodes:
            return importance
        def norm(d):
            v = list(d.values()); lo, hi = min(v), max(v)
            return {k: (x - lo) / (hi - lo) if hi > lo else 0.0 for k, x in d.items()}
        ret = norm({n.id: float(n.retrieval_score) for n in graph.nodes})
        if mode == "retrieval":
            out = ret
        elif mode.startswith("mix:"):
            lam = float(mode.split(":")[1])
            prop = norm({n.id: float(importance.get(n.id, 0.0)) for n in graph.nodes})
            out = {k: (1 - lam) * ret[k] + lam * prop[k] for k in ret}
        else:
            return importance
        # The generator orders prompt chunks by node.importance_score, so keep it in sync
        # with the scores actually used for selection (otherwise prompt order stays GAT-driven).
        for n in graph.nodes:
            n.importance_score = out[n.id]
        return out

    def _topk_prune(self, graph, importance_scores, token_budget):
        """Vanilla-GraphRAG ablation: rank purely by GAT importance and
        greedily fill the token budget — no coherence/provenance term, no
        knapsack optimisation. Isolates the GCP objective's own contribution
        on top of "just using a graph" (RQ1, RQ3)."""
        nodes = graph.nodes
        if not nodes:
            return [], {"tokens_used": 0, "token_budget": token_budget, "total_tokens_raw": 0,
                         "num_selected": 0, "num_candidates": 0, "reduction_ratio": 0.0,
                         "redundancy_ratio": 0.0}

        ranked = sorted(nodes, key=lambda n: importance_scores.get(n.id, n.retrieval_score), reverse=True)
        selected, tokens_used = [], 0
        total_raw = sum(_token_count(n.content, n.modality) for n in nodes)
        for n in ranked:
            cost = _token_count(n.content, n.modality)
            if tokens_used + cost <= token_budget:
                selected.append(n)
                tokens_used += cost

        evidence = [{
            "id": n.id, "content": n.content, "modality": n.modality, "lang": n.lang,
            "source": n.source, "provenance_score": n.provenance_score,
            "retrieval_score": n.retrieval_score, "importance_score": n.importance_score,
        } for n in selected]

        token_stats = {
            "token_budget": token_budget, "tokens_used": tokens_used, "total_tokens_raw": total_raw,
            "reduction_ratio": 1 - tokens_used / max(total_raw, 1),
            "num_selected": len(selected), "num_candidates": len(nodes),
            "redundancy_ratio": 1 - len(selected) / max(len(nodes), 1),
        }
        return evidence, token_stats
