"""
Stage (d) – Provenance-Aware Heterogeneous Graph Attention (PA-HGAT).

Implements the updated model from the TKDE paper (Section IV-D):

  Cosine attention (Eq. 10):
    e_ij^(l) = (1/τ_a) · cos(W_r h_i^(l), W_r h_j^(l))  +  λ · Prov(e_j)
    where W_r = I  (parameter-free) and τ_a is relation-type-specific

  Softmax per relation type r (Eq. 11):
    α_ij^(l,r) = exp(e_ij^(l)) / Σ_{k ∈ N_r(i)} exp(e_ik^(l))

  Layer update averaged over active heads (Eq. 9):
    h_i^(l+1) = (1/|R_i|) · Σ_{r ∈ R_i} σ( Σ_{j ∈ N_r(i)} α_ij^(l,r) · h_j^(l) )
    If R_i = ∅ then h_i^(l+1) = h_i^(l)

  Initial relevance (Eq. 8):
    R_i^(0) = max(0, cos(h_q, h_i))   [rectified for monotonicity]

  Final scores:
    R_i = max(0, cos(h_q, h_i^(L)))   [relevance used by QGCP]
    C_i = (1/|N(i)|) · Σ_{j ∈ N(i)} α_ji^(L, r(j,i)) · W_ji   [coherence, Eq. 13]

Relations (EdgeType enum in builder.py):
  0 = SEMANTIC      τ_s
  1 = STRUCTURAL    τ_s  (same source — use same τ_a as semantic)
  2 = CROSS_MODAL   τ_m
  3 = CROSS_LINGUAL τ_x
"""

import logging
import numpy as np
from graph.builder import EvidenceGraph, EdgeType
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)

# Per-relation temperature constants (indexed by EdgeType)
_DEFAULT_TAU = {
    EdgeType.SEMANTIC:      None,   # use config.graph.cosine_temp (τ_s)
    EdgeType.STRUCTURAL:    None,   # same as τ_s
    EdgeType.CROSS_MODAL:   None,   # use config.graph.cosine_temp_modal (τ_m)
    EdgeType.CROSS_LINGUAL: None,   # use config.graph.cosine_temp_lingual (τ_x)
}


class ProvAwareHGAT:
    """
    Provenance-Aware Heterogeneous Graph Attention Network (PA-HGAT).

    Parameter-free: W_r = I for all r, so no learnable weights.
    Uses NumPy throughout (CPU-safe, Pascal sm_61 compatible).
    """

    def __init__(self, config: PipelineConfig):
        self.num_layers  = config.graph.num_gat_layers
        self.lam         = config.graph.provenance_lambda   # λ in Eq. 10
        # Per-relation temperatures
        self.tau = {
            EdgeType.SEMANTIC:      config.graph.cosine_temp,
            EdgeType.STRUCTURAL:    config.graph.cosine_temp,
            EdgeType.CROSS_MODAL:   config.graph.cosine_temp_modal,
            EdgeType.CROSS_LINGUAL: config.graph.cosine_temp_lingual,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def propagate(
        self, graph: EvidenceGraph, query_embedding: np.ndarray
    ) -> dict[int, float]:
        """
        Run L layers of PA-HGAT propagation.

        Returns:
            dict mapping node_id → importance_score R_i (rectified cosine)
        Side-effects:
            Sets node.importance_score and node.coherence_score on every node.
        """
        n = graph.num_nodes
        if n == 0:
            return {}

        # Stack node embeddings — shape (n, dim); assumed L2-normalised
        H = np.vstack([node.embedding for node in graph.nodes]).astype(np.float32)

        # Eq. (8): R_i^(0) = max(0, cos(h_q, h_i))
        q = query_embedding.astype(np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-9)
        init_rel = np.maximum(0.0, H @ q_norm)   # (n,)

        # L layers of PA-HGAT
        for layer in range(self.num_layers):
            H = self._pahgat_layer(H, graph)

        # Final relevance: R_i = max(0, cos(h_q, h_i^(L)))
        # h_i^(L) was not re-normalised during propagation; normalise now
        norms = np.linalg.norm(H, axis=1, keepdims=True)
        H_norm = H / np.where(norms > 1e-9, norms, 1.0)
        relevance = np.maximum(0.0, H_norm @ q_norm)   # (n,)

        # Coherence C_i (Eq. 13) — compute using final attention weights
        coherence = self._compute_coherence(H_norm, graph)

        # Write scores back into nodes
        scores = {}
        for i, node in enumerate(graph.nodes):
            node.importance_score = float(relevance[i])
            node.coherence_score  = float(coherence[i])
            scores[node.id] = float(relevance[i])

        logger.debug(
            f"PA-HGAT done: R min={relevance.min():.3f} max={relevance.max():.3f} "
            f"| C min={coherence.min():.3f} max={coherence.max():.3f}"
        )
        return scores

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _pahgat_layer(self, H: np.ndarray, graph: EvidenceGraph) -> np.ndarray:
        """
        One PA-HGAT layer — Eqs. (9)-(11).

        For each node i:
          1. For each active relation r, compute cosine attention e_ij^r
             and softmax-normalise within N_r(i).
          2. Aggregate: agg_r = Σ_{j ∈ N_r(i)} α_ij^r · h_j
          3. h_i^{new} = (1/|R_i|) · Σ_r σ(agg_r)
             If no neighbours: h_i^{new} = h_i  (identity)
        """
        n = H.shape[0]
        H_new = H.copy()

        for i, node in enumerate(graph.nodes):
            # Group neighbours by relation type
            nbrs_by_type: dict[EdgeType, list[tuple[int, float]]] = {
                et: graph.neighbours_by_type(node.id, et)
                for et in EdgeType
            }
            active_types = [et for et, nbrs in nbrs_by_type.items() if nbrs]
            if not active_types:
                continue  # isolated node: identity update

            head_aggs = []
            for et in active_types:
                nbrs = nbrs_by_type[et]
                tau  = self.tau[et]
                agg  = self._aggregate_head(H, i, nbrs, tau, graph.nodes)
                head_aggs.append(np.tanh(agg))    # σ(·)

            # Average over active heads (Eq. 9)
            # GAT_AGG_WEIGHT (default 1.0 = current neighbour-only update). <1 keeps part of the
            # node's own representation (residual / self-loop), as in standard GAT.
            _w = float(__import__("os").environ.get("GAT_AGG_WEIGHT", "1.0"))
            H_new[i] = (1.0 - _w) * H[i] + _w * np.mean(head_aggs, axis=0)

        return H_new

    def _aggregate_head(
        self,
        H: np.ndarray,
        i: int,
        neighbours: list[tuple[int, float]],
        tau: float,
        nodes,
    ) -> np.ndarray:
        """
        Compute one relation head's aggregated representation for node i.

        Eq. (10): e_ij = (1/τ) · cos(h_i, h_j) + λ · Prov(e_j)
        Eq. (11): α_ij = softmax over N_r(i)
        """
        hi      = H[i]
        hi_norm = hi / (np.linalg.norm(hi) + 1e-9)

        raw_scores = []
        j_indices  = []
        for j_id, w_ij in neighbours:
            hj      = H[j_id]
            hj_norm = hj / (np.linalg.norm(hj) + 1e-9)
            cos_val = float(hi_norm @ hj_norm)
            prov_j  = float(nodes[j_id].provenance_score)
            e_ij    = cos_val / tau + self.lam * prov_j
            raw_scores.append(e_ij)
            j_indices.append(j_id)

        # Softmax normalisation (numerically stable)
        raw = np.array(raw_scores, dtype=np.float32)
        raw -= raw.max()
        exp_raw = np.exp(raw)
        alphas  = exp_raw / (exp_raw.sum() + 1e-9)

        # Aggregate  (W_r = I, so just h_j directly)
        agg = np.zeros(H.shape[1], dtype=np.float32)
        for k, j_id in enumerate(j_indices):
            agg += alphas[k] * H[j_id]

        return agg

    def _compute_coherence(
        self, H_norm: np.ndarray, graph: EvidenceGraph
    ) -> np.ndarray:
        """
        Coherence C_i (Eq. 13):
          C_i = (1/|N(i)|) · Σ_{j ∈ N(i)} α_ji^{L, r(j,i)} · W_ji

        where α_ji is computed from the *final* layer representations H_norm,
        and W_ji is the stored edge weight.

        Simplified: we re-derive the final-layer attention weight for each
        (j→i) edge using the same cosine formula, then weight by W_ji.
        """
        n = len(graph.nodes)
        coherence = np.zeros(n, dtype=np.float32)

        for i, node in enumerate(graph.nodes):
            nbrs_full = graph.adj.get(node.id, [])
            if not nbrs_full:
                continue

            # Re-compute attention weights α_ji from j→i perspective
            # Group by relation type to get proper softmax denominators
            nbrs_by_type: dict[EdgeType, list[tuple[int, float]]] = {}
            for j_id, w_ji, et in nbrs_full:
                nbrs_by_type.setdefault(et, []).append((j_id, w_ji))

            total = 0.0
            count = 0
            for et, nbrs in nbrs_by_type.items():
                tau = self.tau[et]
                # Compute e_ij scores for softmax
                hi_norm = H_norm[i]
                raw_e = []
                for j_id, w_ji in nbrs:
                    hj_norm = H_norm[j_id]
                    cos_val = float(hi_norm @ hj_norm)
                    prov_j  = float(graph.nodes[j_id].provenance_score)
                    raw_e.append(cos_val / tau + self.lam * prov_j)

                raw = np.array(raw_e, dtype=np.float32)
                raw -= raw.max()
                exp_raw = np.exp(raw)
                alphas  = exp_raw / (exp_raw.sum() + 1e-9)

                for k, (j_id, w_ji) in enumerate(nbrs):
                    total += alphas[k] * w_ji
                    count += 1

            coherence[i] = total / count if count > 0 else 0.0

        return coherence


# ---------------------------------------------------------------------------
# Backwards-compat alias so existing code that imports GraphAttentionNetwork
# continues to work during the transition.
# ---------------------------------------------------------------------------
class GraphAttentionNetwork(ProvAwareHGAT):
    """Legacy alias → ProvAwareHGAT (PA-HGAT)."""
    pass
