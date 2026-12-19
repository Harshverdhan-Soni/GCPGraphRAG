"""
Stage (e) – Query-Aware Graph Context Pruning (QGCP).

Implements Algorithm 1 from the TKDE paper exactly, including the two
critical fixes absent from the original codebase:

  Fix 1 (Issue I-2): Density-floor stopping rule ε
    The while-loop in Algorithm 1 line 13 requires:
       [U(S∪{v}) − U(S)] / t(v) ≥ ε
    Without this, the greedy loop fills the entire budget and produces
    0% context reduction even when all candidates are retrieved.

  Fix 2 (Issue I-3): Best-singleton check (Algorithm 1 line 10)
    Algorithm returns max(density_greedy_result, best_feasible_singleton)
    Required for the ½(1-1/e) approximation guarantee at c=0.

4-component utility function (Eq. 4):
  U(S, q) = α · Σ_{v∈S} R_v  +  β · Σ_{v∈S} C_v  +  γ · Σ_{v∈S} P_v  +  δ · D(S)
  D(S) = (1/|V|) · Σ_{u∈V} max_{v∈S} sim(u, v)    [facility-location coverage]

Marginal gain (Eq. 6):
  Δ(v|S) = α·R_v + β·C_v + γ·P_v + (δ/|V|)·Σ_{u∈V} max(0, sim(u,v) − m_S(u))
  where m_S(u) = max_{v∈S} sim(u, v)
"""

import logging
import re
import numpy as np
from itertools import combinations

from graph.builder import EvidenceGraph, EvidenceNode
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)


class GraphContextPruner:
    """
    Token-budget–aware evidence selector — Algorithm 1 (QGCP).

    Implements the 4-component submodular maximisation under a knapsack
    constraint with a density-floor stopping rule.
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config.gcp
        # Utility weights (α, β, γ, δ)
        self.w_rel  = config.gcp.relevance_weight
        self.w_coh  = config.gcp.coherence_weight
        self.w_prov = config.gcp.provenance_weight
        self.w_div  = config.gcp.diversity_weight
        # Algorithm 1 control
        self.eps    = config.gcp.density_floor    # ε
        self.c      = config.gcp.seed_enum_size   # c (seed enumeration size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prune(
        self,
        graph: EvidenceGraph,
        importance_scores: dict[int, float],
        token_budget: int,
    ) -> tuple[list[dict], dict]:
        """
        Select a compact, coherent, diverse evidence subset under token budget.

        Args:
            graph             : EvidenceGraph (nodes carry embeddings & scores)
            importance_scores : {node_id → GAT final relevance R_i}
            token_budget      : T_max (Eq. 3)

        Returns:
            pruned_evidence : list of evidence dicts
            token_stats     : dict with budget, used, reduction_ratio, etc.
        """
        nodes = graph.nodes
        if not nodes:
            return [], {"tokens_used": 0, "token_budget": token_budget}

        V = nodes   # |V| candidates
        N = len(V)
        total_tokens_available = sum(self._token_count(nd) for nd in V)

        # Precompute per-node costs
        costs = np.array([self._token_count(nd) for nd in V], dtype=np.float32)

        # Per-node scores already computed by PA-HGAT
        R = np.array([
            max(0.0, importance_scores.get(nd.id, nd.retrieval_score))
            for nd in V
        ], dtype=np.float32)

        C = np.array([nd.coherence_score  for nd in V], dtype=np.float32)
        P = np.array([nd.provenance_score for nd in V], dtype=np.float32)

        # Pairwise similarity matrix for D(S) — shape (N, N)
        # sim(u, v) = max(0, cos(e_u, e_v))  [rectified cosine]
        H = np.vstack([nd.embedding for nd in V]).astype(np.float32)
        norms = np.linalg.norm(H, axis=1, keepdims=True)
        H_norm = H / np.where(norms > 1e-9, norms, 1.0)
        Sim = np.maximum(0.0, H_norm @ H_norm.T)   # (N, N), sim ∈ [0, 1]

        # ── Algorithm 1, line 10: best feasible singleton ────────────────
        # S_best ← argmax_{v: t(v) ≤ T_max} U({v})
        S_best_ids: list[int] = []
        best_util  = -1.0
        for idx in range(N):
            if costs[idx] <= token_budget:
                u_single = self._utility_singleton(idx, R, C, P, Sim, N)
                if u_single > best_util:
                    best_util   = u_single
                    S_best_ids  = [idx]

        # ── Algorithm 1, lines 11-18: seed enumeration ──────────────────
        # enumerate all feasible seeds S_0 ⊆ V with |S_0| ≤ c
        seed_sets: list[list[int]] = [[]]   # always include ∅ (pure greedy)
        if self.c >= 1:
            feasible = [i for i in range(N) if costs[i] <= token_budget]
            for sz in range(1, self.c + 1):
                for combo in combinations(feasible, sz):
                    if sum(costs[list(combo)]) <= token_budget:
                        seed_sets.append(list(combo))

        for seed in seed_sets:
            selected_ids, tokens_used = self._greedy_from_seed(
                seed, V, N, costs, R, C, P, Sim, token_budget
            )
            u_val = self._utility(selected_ids, R, C, P, Sim, N)
            if u_val > best_util:
                best_util   = u_val
                S_best_ids  = selected_ids

        # ── Assemble output ──────────────────────────────────────────────
        selected_ids_set = set(S_best_ids)
        selected_nodes   = [V[i] for i in S_best_ids]
        tokens_used      = int(sum(costs[i] for i in S_best_ids))

        logger.info(
            f"QGCP selected {len(selected_nodes)}/{N} nodes "
            f"| tokens {tokens_used}/{token_budget} "
            f"| reduction {1 - tokens_used/max(total_tokens_available,1):.1%}"
        )

        pruned_evidence = [self._node_to_dict(nd) for nd in selected_nodes]
        token_stats = {
            "token_budget":     token_budget,
            "tokens_used":      tokens_used,
            "total_tokens_raw": total_tokens_available,
            "reduction_ratio":  1 - tokens_used / max(total_tokens_available, 1),
            "num_selected":     len(selected_nodes),
            "num_candidates":   N,
            "redundancy_ratio": 1 - len(selected_nodes) / max(N, 1),
        }
        return pruned_evidence, token_stats

    # ------------------------------------------------------------------
    # Core greedy loop (Algorithm 1 lines 12-16)
    # ------------------------------------------------------------------

    def _greedy_from_seed(
        self,
        seed: list[int],
        V: list[EvidenceNode],
        N: int,
        costs: np.ndarray,
        R: np.ndarray,
        C: np.ndarray,
        P: np.ndarray,
        Sim: np.ndarray,
        T_max: int,
    ) -> tuple[list[int], int]:
        """
        Run the density-greedy selection loop starting from seed S_0.

        Returns (selected_ids, tokens_used).
        """
        selected = list(seed)
        selected_set = set(selected)
        budget_used  = int(sum(costs[i] for i in selected))

        # Running coverage maximums m_S(u) for D(S) marginal gain
        # m_S(u) = max_{v∈S} sim(u, v)  — vector of length N
        m_S = np.zeros(N, dtype=np.float32)
        for v in selected:
            m_S = np.maximum(m_S, Sim[v])   # Sim[v] = sim(u, v) for all u

        while True:
            best_v    = -1
            best_dens = -1.0

            for v in range(N):
                if v in selected_set:
                    continue
                cost_v = float(costs[v])
                if budget_used + cost_v > T_max:
                    continue

                # Marginal gain Δ(v|S) — Eq. (6)
                delta_v = self._marginal_gain(v, m_S, R, C, P, Sim, N)
                # GCP_COST_EXP (default 1.0 = paper's density rule Δ/t); <1 favours relevance over cheapness
                density = delta_v / (max(cost_v, 1.0) ** float(__import__("os").environ.get("GCP_COST_EXP", "1.0")))

                if density > best_dens:
                    best_dens = density
                    best_v    = v

            # Algorithm 1 line 13: stop if best density < ε
            if best_v < 0 or best_dens < self.eps:
                break

            # Add best_v to selection
            selected.append(best_v)
            selected_set.add(best_v)
            budget_used += int(costs[best_v])
            m_S = np.maximum(m_S, Sim[best_v])   # update running max

        return selected, budget_used

    # ------------------------------------------------------------------
    # Utility & marginal gain
    # ------------------------------------------------------------------

    def _utility(
        self,
        ids: list[int],
        R: np.ndarray,
        C: np.ndarray,
        P: np.ndarray,
        Sim: np.ndarray,
        N: int,
    ) -> float:
        """
        U(S) = α·ΣR + β·ΣC + γ·ΣP + δ·D(S)   [Eq. 4]
        """
        if not ids:
            return 0.0
        modular  = (
            self.w_rel  * R[ids].sum()
          + self.w_coh  * C[ids].sum()
          + self.w_prov * P[ids].sum()
        )
        # D(S) = (1/|V|) · Σ_u max_{v∈S} sim(u,v)
        m = np.zeros(N, dtype=np.float32)
        for v in ids:
            m = np.maximum(m, Sim[v])
        d_S = float(m.sum()) / N
        return float(modular + self.w_div * d_S)

    def _utility_singleton(
        self,
        idx: int,
        R: np.ndarray,
        C: np.ndarray,
        P: np.ndarray,
        Sim: np.ndarray,
        N: int,
    ) -> float:
        """Fast path for U({v}) — avoids allocating a list."""
        d_S = float(Sim[idx].sum()) / N
        return float(
            self.w_rel  * R[idx]
          + self.w_coh  * C[idx]
          + self.w_prov * P[idx]
          + self.w_div  * d_S
        )

    def _marginal_gain(
        self,
        v: int,
        m_S: np.ndarray,
        R: np.ndarray,
        C: np.ndarray,
        P: np.ndarray,
        Sim: np.ndarray,
        N: int,
    ) -> float:
        """
        Δ(v|S) = α·R_v + β·C_v + γ·P_v + (δ/|V|)·Σ_u max(0, sim(u,v) − m_S(u))
        [Eq. 6]
        """
        # Redundancy-aware relevance (opt-in; GCP_REDUND=0 keeps the paper's modular relevance).
        # A candidate's relevance credit is reduced when it is near-identical to something already
        # selected: factor = 1 - rho * clip((max_sim_to_S - tau) / (1 - tau), 0, 1).
        _os = __import__("os")
        _rho = float(_os.environ.get("GCP_REDUND", "0"))
        if _rho > 0.0:
            _tau = float(_os.environ.get("GCP_REDUND_TAU", "0.85"))
            _f = 1.0 - _rho * min(1.0, max(0.0, (float(m_S[v]) - _tau) / max(1e-6, 1.0 - _tau)))
        else:
            _f = 1.0
        modular_gain = (
            self.w_rel  * float(R[v]) * _f
          + self.w_coh  * float(C[v])
          + self.w_prov * float(P[v])
        )
        # Facility-location coverage gain
        coverage_gain = float(np.maximum(0.0, Sim[v] - m_S).sum()) / N
        return modular_gain + self.w_div * coverage_gain

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    def _token_count(self, node: EvidenceNode) -> int:
        """
        Approximate token count for an evidence unit.
        Text: word-count proxy (accurate ±5%).
        Image/audio: fixed costs matching decoder patch/transcript lengths.
        """
        if node.modality == "text":
            words = len(re.split(r"\s+", str(node.content).strip()))
            return max(1, words)
        elif node.modality == "image":
            return 256   # typical CLIP patch sequence length
        elif node.modality == "audio":
            return 128   # compressed transcript cost
        return 64

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    @staticmethod
    def _node_to_dict(node: EvidenceNode) -> dict:
        return {
            "id":               node.id,
            "content":          node.content,
            "modality":         node.modality,
            "lang":             node.lang,
            "source":           node.source,
            "provenance_score": node.provenance_score,
            "retrieval_score":  node.retrieval_score,
            "importance_score": node.importance_score,
            "coherence_score":  node.coherence_score,
        }
