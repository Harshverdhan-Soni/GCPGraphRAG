"""
Evaluation framework for GCP-GraphRAG.

Implements the three-dimensional benchmarking strategy from Section VI:

  1. Retrieval effectiveness : Recall@k, Evidence Relevance Density
  2. Context efficiency      : Redundancy ratio, Tokens per relevance unit,
                               Budget adherence, Effective context reduction
  3. Downstream quality      : Exact Match, F1-score, ROUGE-L
"""

import re
import logging
from collections import Counter
import numpy as np

logger = logging.getLogger(__name__)


# ==========================================================================
# 1. Retrieval Effectiveness
# ==========================================================================

def recall_at_k(retrieved_ids: list[int], relevant_ids: set[int], k: int) -> float:
    """Recall@k: fraction of relevant documents in the top-k retrieved."""
    top_k = set(retrieved_ids[:k])
    if not relevant_ids:
        return 0.0
    return len(top_k & relevant_ids) / len(relevant_ids)


def evidence_relevance_density(evidence: list[dict], threshold: float = 0.5) -> float:
    """
    Fraction of selected evidence units with importance_score ≥ threshold.
    Higher is better — measures how much 'dead weight' GCP removed.
    """
    if not evidence:
        return 0.0
    high_rel = sum(1 for e in evidence if e.get("importance_score", 0) >= threshold)
    return high_rel / len(evidence)


# ==========================================================================
# 2. Context Efficiency
# ==========================================================================

def redundancy_ratio(evidence: list[dict], similarity_threshold: float = 0.85) -> float:
    """
    Approximate fraction of evidence pairs with high content overlap
    (naive word-overlap Jaccard — replace with embedding cosine in production).
    """
    n = len(evidence)
    if n < 2:
        return 0.0

    def tokens(text: str) -> set:
        return set(re.split(r"\W+", text.lower()))

    pairs_redundant = 0
    total_pairs = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            a = tokens(str(evidence[i].get("content", "")))
            b = tokens(str(evidence[j].get("content", "")))
            jaccard = len(a & b) / max(len(a | b), 1)
            if jaccard >= similarity_threshold:
                pairs_redundant += 1

    return pairs_redundant / max(total_pairs, 1)


def token_budget_adherence(token_stats: dict) -> float:
    """Fraction of budget used. Closer to 1.0 = better utilisation."""
    used   = token_stats.get("tokens_used", 0)
    budget = token_stats.get("token_budget", 1)
    return min(used / max(budget, 1), 1.0)


def relevance_per_token(evidence: list[dict], token_stats: dict) -> float:
    """
    Mean importance score per consumed token.
    Higher = more relevance packed per token (a key GCP advantage).
    """
    tokens_used = token_stats.get("tokens_used", 1)
    if not evidence or tokens_used == 0:
        return 0.0
    total_relevance = sum(e.get("importance_score", 0) for e in evidence)
    return total_relevance / tokens_used


# ==========================================================================
# 3. Downstream Generation Quality
# ==========================================================================

def exact_match(prediction: str, ground_truth: str) -> float:
    """EM score: 1 if strings match exactly after normalisation, else 0."""
    return float(_normalise(prediction) == _normalise(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1 (standard QA evaluation metric)."""
    pred_tokens = _normalise(prediction).split()
    gt_tokens   = _normalise(ground_truth).split()

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall    = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L (LCS-based) F1 score."""
    pred = _normalise(prediction).split()
    ref  = _normalise(reference).split()

    lcs_len = _lcs(pred, ref)
    if lcs_len == 0:
        return 0.0

    precision = lcs_len / len(pred)
    recall    = lcs_len / len(ref)
    return 2 * precision * recall / (precision + recall)


def evaluate_pipeline(
    prediction: str,
    ground_truth: str,
    retrieved_ids: list[int],
    relevant_ids: set[int],
    evidence: list[dict],
    token_stats: dict,
    k: int = 10,
) -> dict:
    """
    Run the full evaluation suite and return a metrics dictionary.
    """
    return {
        # --- Retrieval ---
        f"recall@{k}":              recall_at_k(retrieved_ids, relevant_ids, k),
        "evidence_density":         evidence_relevance_density(evidence),
        # --- Context efficiency ---
        "redundancy_ratio":         redundancy_ratio(evidence),
        "budget_adherence":         token_budget_adherence(token_stats),
        "relevance_per_token":      relevance_per_token(evidence, token_stats),
        "context_reduction_ratio":  token_stats.get("reduction_ratio", 0),
        # --- Generation quality ---
        "exact_match":              exact_match(prediction, ground_truth),
        "f1":                       f1_score(prediction, ground_truth),
        "rouge_l":                  rouge_l(prediction, ground_truth),
    }


# ==========================================================================
# Helpers
# ==========================================================================

def _normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _lcs(a: list, b: list) -> int:
    """Length of longest common subsequence."""
    m, n = len(a), len(b)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return int(dp[m][n])
