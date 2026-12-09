"""
research/exact_solver.py — exact 0/1 knapsack pruning solver, used only to
answer RQ6 (GCP-GraphRAG_Experimental_Design.md Section 1 & 5): how does the
platform's greedy O(|V| log |V|) pruning solver compare to an exact solver on
small graphs, in both quality and runtime?

Tractable only for small node counts (dynamic programming is O(n * capacity));
EXACT_NODE_LIMIT mirrors the design doc's "<50 nodes" guidance for this
ablation row.
"""
import time

from core.gcp import GraphContextPruner

EXACT_NODE_LIMIT = 50


def exact_prune(graph, importance_scores, token_budget, w_rel, w_coh, w_prov):
    """
    Returns (evidence, token_stats, runtime_seconds) using an exact 0/1
    knapsack (maximises the same relevance/coherence/provenance utility as
    core.gcp.GraphContextPruner, subject to the identical token budget).

    Raises ValueError if the graph has more than EXACT_NODE_LIMIT nodes —
    callers should catch this and fall back to reporting "skipped" for that
    ablation cell rather than silently truncating the graph.
    """
    nodes = graph.nodes
    if not nodes:
        empty = {"tokens_used": 0, "token_budget": token_budget, "total_tokens_raw": 0,
                  "num_selected": 0, "num_candidates": 0, "reduction_ratio": 0.0,
                  "redundancy_ratio": 0.0, "solver": "exact_dp"}
        return [], empty, 0.0

    if len(nodes) > EXACT_NODE_LIMIT:
        raise ValueError(
            f"exact_prune is only tractable for <= {EXACT_NODE_LIMIT} nodes (got {len(nodes)}). "
            f"Use the greedy solver or reduce top_k for this ablation cell."
        )

    t0 = time.perf_counter()

    # Reuse GraphContextPruner's utility formula without going through its
    # __init__ (which reads weights off a full PipelineConfig) — this lets
    # the ablation sweep vary (w_rel, w_coh, w_prov) independently of the
    # rest of the config.
    pruner = GraphContextPruner.__new__(GraphContextPruner)
    pruner.w_rel, pruner.w_coh, pruner.w_prov = w_rel, w_coh, w_prov
    utilities = pruner._compute_utilities(nodes, graph, importance_scores)

    n = len(nodes)
    costs  = [pruner._token_count(nd) for nd in nodes]
    # Scale utilities to integers for exact DP (0/1 knapsack requires integer
    # or at least comparably-quantised values; 1000x preserves 3 decimal places).
    values = [int(round(utilities[nd.id] * 1000)) for nd in nodes]
    capacity = max(int(token_budget), 0)

    # dp[i][c] = best total value achievable using the first i items within
    # capacity c. Full 2D table (n <= 50, capacity typically <= 8192) is
    # cheap enough to keep for exact backtracking/reconstruction.
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost, val = costs[i - 1], values[i - 1]
        row_prev, row = dp[i - 1], dp[i]
        for c in range(capacity + 1):
            row[c] = row_prev[c]
            if cost <= c:
                cand = row_prev[c - cost] + val
                if cand > row[c]:
                    row[c] = cand

    # Backtrack to find which items were selected.
    selected_idx = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            selected_idx.append(i - 1)
            c -= costs[i - 1]
    selected_idx.reverse()

    runtime_s = time.perf_counter() - t0

    selected = [nodes[i] for i in selected_idx]
    tokens_used = sum(costs[i] for i in selected_idx)
    total_raw = sum(costs)

    evidence = [GraphContextPruner._node_to_dict(nd) for nd in selected]
    token_stats = {
        "token_budget": token_budget, "tokens_used": tokens_used, "total_tokens_raw": total_raw,
        "reduction_ratio": 1 - tokens_used / max(total_raw, 1),
        "num_selected": len(selected), "num_candidates": n,
        "redundancy_ratio": 1 - len(selected) / max(n, 1),
        "solver": "exact_dp", "optimal_utility": dp[n][capacity] / 1000.0,
    }
    return evidence, token_stats, runtime_s
