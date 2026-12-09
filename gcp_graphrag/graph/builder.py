"""
Stage (c) – Multimodal Evidence Graph Construction.

Implements G = (V, E_G, W) from the TKDE paper:
  - Nodes v_i represent retrieved evidence units (text / image / audio)
  - 4 edge types (Eq. 7):
      1. Semantic:     cos(h_i, h_j) > τ_s   (same modality, different source)
      2. Structural:   same source document   (always add, weight ≥ 0.5)
      3. Cross-modal:  different modality,    cos > τ_m  (τ_m = τ_s × 0.9)
      4. Cross-lingual: different language,   cos > τ_x  (configurable)
  - Edge weights W_ij = cos(h_i, h_j) for all types

Each edge is tagged with its type integer (0-3) so PA-HGAT can
route through the correct relation-specific attention head.
"""

import logging
from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)


class EdgeType(IntEnum):
    SEMANTIC    = 0   # τ_s  — same modality, different source
    STRUCTURAL  = 1   # same source document
    CROSS_MODAL = 2   # τ_m  — different modality
    CROSS_LINGUAL = 3 # τ_x  — different language (NEW in TKDE)


@dataclass
class EvidenceNode:
    id: int
    content: str
    modality: str          # 'text' | 'image' | 'audio'
    lang: str
    source: str
    embedding: np.ndarray  # shape (dim,), L2-normalised
    retrieval_score: float
    provenance_score: float = 1.0
    importance_score: float = 0.0   # filled in by PA-HGAT
    coherence_score: float = 0.0    # C_i (Eq. 13), filled in by PA-HGAT


@dataclass
class EvidenceEdge:
    """Typed edge for PA-HGAT relation-specific heads."""
    src: int
    dst: int
    weight: float
    edge_type: EdgeType


@dataclass
class EvidenceGraph:
    """Heterogeneous evidence graph G = (V, E_G, W)."""
    nodes: list[EvidenceNode] = field(default_factory=list)
    # Adjacency: adj[i] = [(j, weight, edge_type), ...]
    adj: dict[int, list[tuple[int, float, EdgeType]]] = field(default_factory=dict)
    # All typed edges (for PA-HGAT head routing)
    edges: list[EvidenceEdge] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def density(self) -> float:
        n = self.num_nodes
        if n < 2:
            return 0.0
        return self.num_edges / (n * (n - 1) / 2)

    def neighbours(self, node_id: int) -> list[tuple[int, float]]:
        """Return (neighbour_id, weight) pairs — type-agnostic for GCP utility."""
        return [(j, w) for j, w, _ in self.adj.get(node_id, [])]

    def neighbours_by_type(
        self, node_id: int, edge_type: EdgeType
    ) -> list[tuple[int, float]]:
        """Return (neighbour_id, weight) pairs filtered by edge type."""
        return [
            (j, w)
            for j, w, et in self.adj.get(node_id, [])
            if et == edge_type
        ]


class EvidenceGraphBuilder:
    """
    Constructs a 4-type heterogeneous evidence graph from
    a list of candidate evidence units.
    """

    def __init__(self, config: PipelineConfig):
        self.threshold_semantic   = config.graph.edge_threshold          # τ_s
        self.threshold_modal      = config.graph.edge_threshold * 0.9    # τ_m
        self.threshold_lingual    = config.graph.cross_lingual_threshold  # τ_x

    def build(self, candidates: list[dict], query_embedding: np.ndarray) -> EvidenceGraph:
        """
        Build G = (V, E_G, W) from retrieved candidates.

        Edge types (Eq. 7):
          1. Semantic similarity:     cos(h_i, h_j) > τ_s
          2. Structural proximity:    same source document
          3. Cross-modal alignment:   different modalities, cos > τ_m
          4. Cross-lingual:           different languages,  cos > τ_x  [NEW]
        """
        graph = EvidenceGraph()

        # ── Build nodes ───────────────────────────────────────────────────
        for i, c in enumerate(candidates):
            emb = self._get_or_stub_embedding(c, i)
            node = EvidenceNode(
                id=i,
                content=c.get("content", ""),
                modality=c.get("modality", "text"),
                lang=c.get("lang", "en"),
                source=c.get("source", f"doc_{i}"),
                embedding=emb,
                retrieval_score=c.get("score", 0.0),
                provenance_score=c.get("provenance_score", 1.0),
            )
            graph.nodes.append(node)
            graph.adj[i] = []

        # ── Build edges (upper triangle, then mirror) ─────────────────────
        n = graph.num_nodes
        for i in range(n):
            for j in range(i + 1, n):
                ni, nj = graph.nodes[i], graph.nodes[j]
                result = self._classify_edge(ni, nj)
                if result is not None:
                    weight, etype = result
                    graph.adj[i].append((j, weight, etype))
                    graph.adj[j].append((i, weight, etype))
                    graph.edges.append(EvidenceEdge(i, j, weight, etype))

        logger.debug(
            f"Graph built: {graph.num_nodes} nodes, "
            f"{graph.num_edges} edges, density={graph.density:.3f}"
        )
        return graph

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _classify_edge(
        self, ni: EvidenceNode, nj: EvidenceNode
    ) -> tuple[float, EdgeType] | None:
        """
        Determine edge weight and type for (ni, nj).
        Returns (weight, EdgeType) or None if no edge should be added.

        Priority order (highest specificity wins when multiple conditions hold):
          structural > cross-lingual > cross-modal > semantic
        """
        cos_sim = float(np.dot(ni.embedding, nj.embedding))  # both L2-normalised

        # 1. Structural proximity: same source → always add
        if ni.source == nj.source:
            return (max(cos_sim, 0.5), EdgeType.STRUCTURAL)

        same_modality = ni.modality == nj.modality
        same_lang     = ni.lang == nj.lang

        # 2. Cross-lingual: different language (regardless of modality)
        if not same_lang:
            if cos_sim > self.threshold_lingual:
                return (cos_sim, EdgeType.CROSS_LINGUAL)
            return None

        # 3. Cross-modal: different modality (same language)
        if not same_modality:
            if cos_sim > self.threshold_modal:
                return (cos_sim, EdgeType.CROSS_MODAL)
            return None

        # 4. Semantic: same modality, same language, different source
        if cos_sim > self.threshold_semantic:
            return (cos_sim, EdgeType.SEMANTIC)
        return None

    @staticmethod
    def _get_or_stub_embedding(candidate: dict, idx: int) -> np.ndarray:
        """
        Return the stored embedding if available; otherwise generate a stub.
        In production the embedder always stores the embedding in the metadata.
        """
        if "embedding" in candidate and candidate["embedding"] is not None:
            vec = np.asarray(candidate["embedding"], dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 1e-9 else vec
        # Reproducible stub for testing (dim=1024 to match BGE-M3)
        rng = np.random.default_rng(idx)
        vec = rng.standard_normal(1024).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-9 else vec
