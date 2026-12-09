"""
GCP-GraphRAG: End-to-end pipeline orchestrator.

Usage:
    from pipeline import GCPGraphRAGPipeline
    pipeline = GCPGraphRAGPipeline()
    result = pipeline.run(query="What are drone regulations in India?", modalities=["text"])
"""

import time
import logging
from typing import Optional
from config.settings import PipelineConfig
from retrieval.embedder import MultimodalEmbedder
from retrieval.indexer import FAISSIndexer
from retrieval.retriever import CandidateRetriever
from graph.builder import EvidenceGraphBuilder
from graph.gat import GraphAttentionNetwork
from core.gcp import GraphContextPruner
from generation.generator import MultilingualGenerator
from utils.logger import setup_logger

logger = setup_logger(__name__)


class GCPGraphRAGPipeline:
    """
    Full GCP-GraphRAG pipeline as described in the paper.

    Pipeline stages:
        (a) Multimodal Embedding & Indexing
        (b) Initial Candidate Retrieval
        (c) Multimodal Evidence Graph Construction
        (d) Query-Conditioned Graph Relevance Propagation (GAT)
        (e) Graph Context Pruning (GCP) & Response Generation
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        logger.info("Initialising GCP-GraphRAG pipeline...")

        # Stage (a): Embedding
        self.embedder = MultimodalEmbedder(self.config)

        # FAISS vector index
        self.indexer = FAISSIndexer(self.config)

        # Stage (b): Retrieval
        self.retriever = CandidateRetriever(self.indexer, self.config)

        # Stage (c): Graph construction
        self.graph_builder = EvidenceGraphBuilder(self.config)

        # Stage (d): GAT relevance propagation
        self.gat = GraphAttentionNetwork(self.config)

        # Stage (e): GCP optimization
        self.pruner = GraphContextPruner(self.config)

        # Generation
        self.generator = MultilingualGenerator(self.config)

        logger.info("Pipeline ready.")

    def index_corpus(self, documents: list[dict]) -> None:
        """
        Embed and index a corpus of documents.

        Args:
            documents: List of dicts with keys:
                - 'content': str | bytes  (text, image bytes, or audio bytes)
                - 'modality': 'text' | 'image' | 'audio'
                - 'source': str  (provenance identifier)
                - 'lang': str  (BCP-47 language tag, e.g. 'hi', 'en', 'ta')
        """
        logger.info(f"Indexing {len(documents)} documents...")
        embeddings, metadata = self.embedder.encode_corpus(documents)
        self.indexer.build(embeddings, metadata)
        logger.info("Corpus indexed.")

    def run(self, query: str, lang: str = "en", top_k: int = None) -> dict:
        """
        Run the full GCP-GraphRAG pipeline on a query.

        Args:
            query: User query string (any supported language).
            lang:  BCP-47 language code for the query.
            top_k: Override default candidate retrieval count.

        Returns:
            dict with keys:
                - 'response': str          Final grounded response
                - 'pruned_evidence': list  Selected evidence units
                - 'graph_stats': dict      Graph metrics
                - 'token_stats': dict      Token budget metrics
                - 'latency_ms': float      Total pipeline latency
        """
        t0 = time.perf_counter()
        top_k = top_k or self.config.retrieval.top_k

        # --- Stage (b): Encode query + retrieve candidates ---
        logger.info("[Stage b] Encoding query and retrieving candidates...")
        query_embedding = self.embedder.encode_query(query, lang=lang)
        candidates = self.retriever.retrieve(query_embedding, top_k=top_k)
        logger.info(f"  Retrieved {len(candidates)} candidates.")

        # --- Stage (c): Build heterogeneous evidence graph ---
        logger.info("[Stage c] Building evidence graph...")
        graph = self.graph_builder.build(candidates, query_embedding)
        logger.info(f"  Graph: {graph.num_nodes} nodes, {graph.num_edges} edges.")

        # --- Stage (d): GAT relevance propagation ---
        logger.info("[Stage d] Running GAT propagation...")
        importance_scores = self.gat.propagate(graph, query_embedding)
        logger.info(f"  Importance scores computed for {len(importance_scores)} nodes.")

        # --- Stage (e): GCP optimization ---
        logger.info("[Stage e] Pruning with GCP...")
        token_budget = self._compute_token_budget(query)
        pruned_evidence, token_stats = self.pruner.prune(
            graph=graph,
            importance_scores=importance_scores,
            token_budget=token_budget,
        )
        logger.info(
            f"  Pruned to {len(pruned_evidence)} units "
            f"({token_stats['tokens_used']}/{token_budget} tokens)."
        )

        # --- Generation ---
        logger.info("[Generation] Generating grounded response...")
        response = self.generator.generate(
            query=query,
            evidence=pruned_evidence,
            lang=lang,
        )

        latency = (time.perf_counter() - t0) * 1000
        logger.info(f"Pipeline complete in {latency:.1f} ms.")

        return {
            "response": response,
            "pruned_evidence": pruned_evidence,
            "graph_stats": {
                "num_nodes": graph.num_nodes,
                "num_edges": graph.num_edges,
                "density": graph.density,
            },
            "token_stats": token_stats,
            "latency_ms": latency,
        }

    def _compute_token_budget(self, query: str) -> int:
        """Eq. (3): Tmax = Tctx - (Tq + Ts)"""
        tq = len(query.split())            # rough proxy; replace with tokenizer count
        return self.config.model.context_length - tq - self.config.model.system_prompt_tokens
