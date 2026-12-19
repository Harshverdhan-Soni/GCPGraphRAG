"""
research/runner.py — orchestrates the baseline x dataset x seed grid described
in GCP-GraphRAG_Experimental_Design.md, and the ablation grid in Section 5,
producing paper-ready aggregated tables: mean +/- std over seeds (Section 6),
plus a paired significance test of GCP-GraphRAG vs. every other baseline on
the primary metric (F1).

Outputs three artefacts per run under gcp_graphrag/research_results/:
  <tag>_<dataset>_<timestamp>.json   full results incl. per-query rows
  <tag>_<dataset>_<timestamp>.csv    per-query rows (for external stats tools)
  <tag>_<dataset>_<timestamp>.md     paper-ready Markdown summary table
"""
import csv
import json
import time
import logging
from pathlib import Path
from datetime import datetime

from config.settings import PipelineConfig, RetrievalConfig, GraphConfig, GCPConfig, ModelConfig, EmbeddingConfig
from config import model_registry
from corpus.store import load_all

from research.baseline_pipeline import ResearchPipeline, BASELINES, BASELINE_LABELS
from research import datasets as ds
from research.metrics import score_run, METRIC_KEYS
from research.stats import mean_std, paired_ttest, paired_bootstrap_test, significance_stars
from research.ablation import ABLATION_GRID, iter_ablation_configs
from research.exact_solver import exact_prune, EXACT_NODE_LIMIT

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "research_results"
PRIMARY_METRIC = "f1"

PCT_METRICS = {"exact_match", "f1", "rouge_l", "bertscore_f1", "recall@5", "recall@10",
               "mrr", "evidence_density", "redundancy_ratio", "budget_adherence",
               "context_reduction"}


# ── Config plumbing ─────────────────────────────────────────────────────────

def _cfg_from_dict(d: dict) -> PipelineConfig:
    """Builds a PipelineConfig from a flat dict shaped like the UI's
    ConfigPayload / DEFAULT_CONFIG, falling back to PipelineConfig defaults
    for anything not supplied.

    embedding_dim is deliberately NOT read from `d` — it's always resolved
    from model_registry.embedding_dim(text_model) so the two can never drift
    out of sync (which is exactly the bug class that motivated
    config/active_state.py + corpus/reindex.py: a stale embedding_dim next
    to a changed text_model silently corrupts the FAISS index shape)."""
    base = PipelineConfig()
    text_model = d.get("text_model", base.embedding.text_model)
    try:
        dim = model_registry.embedding_dim(text_model)
    except ValueError:
        dim = base.embedding.embedding_dim
    return PipelineConfig(
        embedding=EmbeddingConfig(
            text_model=text_model,
            vision_model=base.embedding.vision_model,
            audio_model=base.embedding.audio_model,
            embedding_dim=dim,
            use_gpu=d.get("use_gpu", base.embedding.use_gpu),
        ),
        retrieval=RetrievalConfig(
            top_k=d.get("top_k", base.retrieval.top_k),
            faiss_index_type=d.get("faiss_index_type", base.retrieval.faiss_index_type),
        ),
        graph=GraphConfig(
            edge_threshold=d.get("edge_threshold", base.graph.edge_threshold),
            num_gat_layers=d.get("num_gat_layers", base.graph.num_gat_layers),
            num_heads=d.get("num_heads", base.graph.num_heads),
        ),
        gcp=GCPConfig(
            relevance_weight=d.get("relevance_weight", base.gcp.relevance_weight),
            coherence_weight=d.get("coherence_weight", base.gcp.coherence_weight),
            provenance_weight=d.get("provenance_weight", base.gcp.provenance_weight),
            diversity_weight=d.get("diversity_weight", base.gcp.diversity_weight),
            density_floor=d.get("density_floor", base.gcp.density_floor),
            seed_enum_size=d.get("seed_enum_size", base.gcp.seed_enum_size),
            solver=d.get("solver", base.gcp.solver),
        ),
        model=ModelConfig(
            decoder=d.get("decoder", base.model.decoder),
            context_length=d.get("context_length", base.model.context_length),
        ),
        device=d.get("device", base.device),
        seed=d.get("seed", base.seed),
    )


# ── Main experiment (Section 3 baselines x Section 2 datasets) ─────────────

def run_experiment(dataset: str, baselines: list = None, seeds: int = 3,
                    base_cfg: dict = None, limit: int = None,
                    lang: str = None, progress_cb=None, skip: int = 0) -> dict:
    base_cfg = dict(base_cfg or {})
    baselines = [b for b in (baselines or []) if b in BASELINES] or list(BASELINES)

    queries = ds.load_queries(dataset, lang=lang, limit=(limit + skip) if limit else None)[skip:]
    if not queries:
        raise ValueError(
            f"No prepared queries found for dataset '{dataset}'. "
            f"Call /research/datasets/prepare first."
        )

    meta, embs = load_all()
    if len(meta) == 0:
        raise ValueError(
            "Corpus is empty — push the dataset's contexts into corpus/files/ and "
            "let them ingest before running the experiment."
        )

    per_query_rows = []
    n_total = len(queries) * len(baselines) * seeds
    done = 0
    t_start = time.time()

    for seed in range(1, seeds + 1):
        cfg_dict = dict(base_cfg)
        cfg_dict["seed"] = seed
        pcfg = _cfg_from_dict(cfg_dict)
        pipe = ResearchPipeline(pcfg)
        pipe.index_corpus_from_matrix(meta, embs)

        for q in queries:
            query_text = q["question"]
            q_lang = q.get("lang", "en")
            gold = {"gold_answer": q.get("gold_answer", ""),
                    "gold_sources": q.get("gold_sources", []),
                    "lang": q_lang}

            try:
                q_emb, candidates = pipe.encode_and_retrieve(query_text, q_lang, top_k=pcfg.retrieval.top_k)
                token_budget = pipe.compute_token_budget(query_text)
            except Exception as e:
                logger.exception(f"Retrieval failed for query {q.get('id')}")
                for baseline in baselines:
                    per_query_rows.append({"dataset": dataset, "baseline": baseline, "seed": seed,
                                            "qid": q.get("id", query_text[:40]), "error": str(e)})
                    done += 1
                continue

            for baseline in baselines:
                try:
                    result = pipe.run_baseline(baseline, query_text, q_emb, candidates,
                                                lang=q_lang, token_budget=token_budget)
                    scores = score_run(result, gold, retrieved_sources_all_candidates=result.get("retrieved_sources"))
                except Exception as e:
                    logger.exception(f"Query failed (baseline={baseline}, seed={seed})")
                    scores = {"error": str(e)}

                row = {"dataset": dataset, "baseline": baseline, "seed": seed,
                       "qid": q.get("id", query_text[:40]), **scores}
                per_query_rows.append(row)
                done += 1
                if progress_cb:
                    progress_cb(done, n_total, f"{baseline} seed={seed} ({done}/{n_total})")

    aggregated = _aggregate(per_query_rows, baselines)
    significance = _significance_vs_best(per_query_rows, baselines, metric=PRIMARY_METRIC)

    return {
        "dataset": dataset, "baselines": baselines, "baseline_labels": BASELINE_LABELS,
        "seeds": seeds, "n_queries": len(queries), "base_config": base_cfg,
        "timestamp": datetime.now().isoformat(), "elapsed_s": time.time() - t_start,
        "aggregated": aggregated, "significance": significance,
        "per_query": per_query_rows,
    }


def _aggregate(rows: list, baselines: list) -> dict:
    agg = {}
    for b in baselines:
        b_rows = [r for r in rows if r["baseline"] == b and "error" not in r]
        agg[b] = {"label": BASELINE_LABELS.get(b, b), "n": len(b_rows)}
        for m in METRIC_KEYS:
            vals = [r.get(m) for r in b_rows if r.get(m) is not None]
            mean, std = mean_std(vals)
            agg[b][m] = {"mean": mean, "std": std, "n": len(vals)}
    return agg


def _significance_vs_best(rows: list, baselines: list, metric: str = "f1") -> dict:
    best = "gcp_graphrag" if "gcp_graphrag" in baselines else baselines[-1]
    result = {}
    for other in [b for b in baselines if b != best]:
        a_map = {(r["seed"], r["qid"]): r.get(metric) for r in rows if r["baseline"] == best and metric in r}
        b_map = {(r["seed"], r["qid"]): r.get(metric) for r in rows if r["baseline"] == other and metric in r}
        keys = sorted(set(a_map) & set(b_map))
        a_vals = [a_map[k] for k in keys if a_map[k] is not None and b_map[k] is not None]
        b_vals = [b_map[k] for k in keys if a_map[k] is not None and b_map[k] is not None]
        if len(a_vals) < 2:
            continue
        tt = paired_ttest(a_vals, b_vals)
        bt = paired_bootstrap_test(a_vals, b_vals)
        result[other] = {
            "vs": best, "metric": metric, "n_pairs": len(a_vals),
            "paired_ttest": tt, "paired_bootstrap": bt,
            "stars": significance_stars(tt["p_value"] if tt else None),
        }
    return result


# ── Ablation grid (Section 5) ───────────────────────────────────────────────

def run_ablation(dataset: str, dimension: str, baseline: str = "gcp_graphrag",
                  seeds: int = 3, base_cfg: dict = None, limit: int = None,
                  lang: str = None, progress_cb=None) -> dict:
    base_cfg = dict(base_cfg or {})
    if dimension not in ABLATION_GRID:
        raise ValueError(f"Unknown ablation dimension '{dimension}'. Choose from {list(ABLATION_GRID)}")

    queries = ds.load_queries(dataset, lang=lang, limit=limit)
    if not queries:
        raise ValueError(f"No prepared queries found for dataset '{dataset}'.")

    meta, embs = load_all()
    if len(meta) == 0:
        raise ValueError("Corpus is empty — ingest the dataset's contexts before running the ablation.")

    grid = list(iter_ablation_configs(dimension, base_cfg))
    rows = []
    n_total = len(grid) * seeds * len(queries)
    done = 0
    t_start = time.time()

    for value_tuple, cfg_dict in grid:
        value_key = "|".join(str(v) for v in value_tuple)

        # embedding_backbone changes the vector space itself — the corpus's
        # pre-computed `embs` (encoded with whatever model the live corpus
        # currently uses) is only valid for that one model. Re-encode once
        # per grid VALUE (not once per seed — corpus content doesn't depend
        # on the GAT's random seed), then every seed in this cell reuses it.
        # Every other ablation dimension keeps reusing the same `meta`/`embs`
        # exactly as before.
        if dimension == "embedding_backbone":
            probe_cfg = _cfg_from_dict(cfg_dict)
            probe_pipe = ResearchPipeline(probe_cfg)
            cell_embs, cell_meta = probe_pipe.embedder.encode_corpus(meta)
            if len(cell_meta) == 0:
                rows.append({"dataset": dataset, "dimension": dimension, "value": value_key,
                             "seed": 0, "qid": "_all", "error": "embedding backbone produced 0 vectors — check model is installed/cached"})
                done += seeds * len(queries)
                if progress_cb:
                    progress_cb(done, n_total, f"{dimension}={value_key} SKIPPED (0 vectors)")
                continue
        else:
            cell_meta, cell_embs = meta, embs

        for seed in range(1, seeds + 1):
            cfg_dict_s = dict(cfg_dict)
            cfg_dict_s["seed"] = seed
            pcfg = _cfg_from_dict(cfg_dict_s)
            pipe = ResearchPipeline(pcfg)
            pipe.index_corpus_from_matrix(cell_meta, cell_embs)

            for q in queries:
                query_text = q["question"]
                q_lang = q.get("lang", "en")
                gold = {"gold_answer": q.get("gold_answer", ""),
                        "gold_sources": q.get("gold_sources", []), "lang": q_lang}
                qid = q.get("id", query_text[:40])

                try:
                    q_emb, candidates = pipe.encode_and_retrieve(query_text, q_lang, top_k=pcfg.retrieval.top_k)
                    token_budget = pipe.compute_token_budget(query_text)

                    if dimension == "solver" and value_tuple[0] == "exact":
                        scores = _run_exact_solver_cell(pipe, query_text, q_emb, candidates,
                                                         q_lang, token_budget, pcfg, gold)
                    else:
                        result = pipe.run_baseline(baseline, query_text, q_emb, candidates,
                                                    lang=q_lang, token_budget=token_budget)
                        scores = score_run(result, gold, result.get("retrieved_sources"))
                except Exception as e:
                    logger.exception(f"Ablation query failed ({dimension}={value_key}, seed={seed})")
                    scores = {"error": str(e)}

                rows.append({"dataset": dataset, "dimension": dimension, "value": value_key,
                             "seed": seed, "qid": qid, **scores})
                done += 1
                if progress_cb:
                    progress_cb(done, n_total, f"{dimension}={value_key} seed={seed} ({done}/{n_total})")

    aggregated = {}
    for value_tuple, _ in grid:
        key = "|".join(str(v) for v in value_tuple)
        v_rows = [r for r in rows if r["value"] == key and "error" not in r]
        aggregated[key] = {"n": len(v_rows)}
        for m in METRIC_KEYS + ["solver_runtime_s"]:
            vals = [r.get(m) for r in v_rows if r.get(m) is not None]
            mean, std = mean_std(vals)
            aggregated[key][m] = {"mean": mean, "std": std}

    return {
        "dataset": dataset, "dimension": dimension, "baseline": baseline, "seeds": seeds,
        "isolates": ABLATION_GRID[dimension]["isolates"],
        "timestamp": datetime.now().isoformat(), "elapsed_s": time.time() - t_start,
        "aggregated": aggregated, "per_query": rows,
    }


def _run_exact_solver_cell(pipe, query_text, q_emb, candidates, lang, token_budget, pcfg, gold):
    graph = pipe.graph_builder.build(candidates, q_emb)
    if graph.num_nodes > EXACT_NODE_LIMIT:
        return {"error": f"skipped: {graph.num_nodes} nodes exceeds exact-solver limit ({EXACT_NODE_LIMIT})"}

    importance = pipe.gat.propagate(graph, q_emb)
    evidence, token_stats, runtime_s = exact_prune(
        graph, importance, token_budget,
        pcfg.gcp.relevance_weight, pcfg.gcp.coherence_weight, pcfg.gcp.provenance_weight,
    )
    response = pipe.generator.generate(query=query_text, evidence=evidence, lang=lang)
    result = {
        "response": response, "pruned_evidence": evidence, "token_stats": token_stats,
        "graph_stats": {"num_nodes": graph.num_nodes, "num_edges": graph.num_edges, "density": graph.density},
        "retrieved_sources": [c.get("source", "") for c in candidates],
        "latency_ms": runtime_s * 1000,
    }
    scores = score_run(result, gold, result.get("retrieved_sources"))
    scores["solver_runtime_s"] = runtime_s
    return scores


# ── Persistence: JSON + CSV + paper-ready Markdown ──────────────────────────

def save_results(results: dict, tag: str = "experiment") -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{tag}_{results['dataset']}_{ts}"
    json_path = RESULTS_DIR / f"{stem}.json"
    csv_path  = RESULTS_DIR / f"{stem}.csv"
    md_path   = RESULTS_DIR / f"{stem}.md"

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(csv_path, results["per_query"])
    md_path.write_text(to_markdown_table(results), encoding="utf-8")

    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


def save_ablation_results(results: dict) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"ablation_{results['dimension']}_{results['dataset']}_{ts}"
    json_path = RESULTS_DIR / f"{stem}.json"
    csv_path  = RESULTS_DIR / f"{stem}.csv"
    md_path   = RESULTS_DIR / f"{stem}.md"

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(csv_path, results["per_query"])
    md_path.write_text(_ablation_to_markdown(results), encoding="utf-8")

    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


def _write_csv(csv_path: Path, rows: list):
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_cell(m: dict, key: str) -> str:
    d = m.get(key, {})
    if not d or d.get("mean") is None:
        return "—"
    mean, std = d["mean"], d.get("std") or 0.0
    if key in PCT_METRICS:
        return f"{mean*100:.1f} ± {std*100:.1f}"
    return f"{mean:.3f} ± {std:.3f}"


def to_markdown_table(results: dict) -> str:
    lines = [
        f"# GCP-GraphRAG Experimental Results — {results['dataset']}",
        "",
        f"Seeds: {results['seeds']}  |  Queries: {results['n_queries']}  |  "
        f"Generated: {results['timestamp']}",
        "",
        "| Baseline | F1 | EM | ROUGE-L | Recall@5 | Recall@10 | MRR | Ctx Reduction (%) | Budget Adherence (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    sig = results.get("significance", {})
    for b, m in results["aggregated"].items():
        star = sig.get(b, {}).get("stars", "")
        lines.append(
            f"| {m['label']} | {_fmt_cell(m,'f1')}{star} | {_fmt_cell(m,'exact_match')} | "
            f"{_fmt_cell(m,'rouge_l')} | {_fmt_cell(m,'recall@5')} | {_fmt_cell(m,'recall@10')} | "
            f"{_fmt_cell(m,'mrr')} | {_fmt_cell(m,'context_reduction')} | {_fmt_cell(m,'budget_adherence')} |"
        )
    lines += [
        "",
        "Significance: `*` p<0.05, `**` p<0.01, `***` p<0.001 "
        "(paired t-test on F1, paired by seed+query, vs. the strongest baseline).",
        "",
        "Report every number above as mean ± std over ≥ 3 seeds "
        "(GCP-GraphRAG_Experimental_Design.md Section 6) before quoting it in a paper.",
    ]
    return "\n".join(lines)


def _ablation_to_markdown(results: dict) -> str:
    lines = [
        f"# Ablation: {results['dimension']} — {results['dataset']}",
        "",
        f"Isolates: {results['isolates']}",
        "",
        f"Baseline pipeline: {results['baseline']}  |  Seeds: {results['seeds']}  |  "
        f"Generated: {results['timestamp']}",
        "",
        "| Value | F1 | ROUGE-L | Recall@5 | Ctx Reduction (%) | Solver Runtime (s) |",
        "|---|---|---|---|---|---|",
    ]
    for value_key, m in results["aggregated"].items():
        lines.append(
            f"| {value_key} | {_fmt_cell(m,'f1')} | {_fmt_cell(m,'rouge_l')} | "
            f"{_fmt_cell(m,'recall@5')} | {_fmt_cell(m,'context_reduction')} | "
            f"{_fmt_cell(m,'solver_runtime_s')} |"
        )
    return "\n".join(lines)
