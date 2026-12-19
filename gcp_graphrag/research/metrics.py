"""
research/metrics.py — the metric set from GCP-GraphRAG_Experimental_Design.md
Section 4, mapped onto fields already produced by utils/evaluation.py plus the
retrieval-effectiveness metrics (Recall@k, MRR) that require gold supporting
sources (HotpotQA/MuSiQue titles, IndicQA pseudo-titles, DocVQA image names).

BERTScore is optional: only used if the `bert_score` package is installed
(guarded import) — F1/EM/ROUGE-L (always available) remain the primary
generation-quality metrics per the design doc.
"""
import re
import logging

from utils.evaluation import (
    exact_match, f1_score, rouge_l,
    evidence_relevance_density, redundancy_ratio,
    token_budget_adherence, relevance_per_token,
)

logger = logging.getLogger(__name__)

try:
    from bert_score import score as _bertscore_fn
    _HAS_BERTSCORE = True
except ImportError:
    _HAS_BERTSCORE = False

METRIC_KEYS = [
    "exact_match", "f1", "rouge_l", "bertscore_f1",
    "recall@5", "recall@10", "mrr",
    "evidence_density", "redundancy_ratio",
    "budget_adherence", "relevance_per_token", "context_reduction",
    "latency_ms",
]


def _norm_title(s: str) -> str:
    """Normalise a title/source for matching: HTML-unescape (&quot; etc.),
    treat underscores as spaces (corpus sources are file stems like
    'Scott_Derrickson'), strip, lowercase, collapse whitespace."""
    import html
    t = html.unescape(str(s)).replace("_", " ")
    return re.sub(r"\s+", " ", t.strip().lower())


def recall_at_k(retrieved_sources, gold_sources, k):
    """Fraction of gold supporting sources found in the top-k retrieved
    sources (by retrieval/rerank order, pre-pruning)."""
    if not gold_sources:
        return None
    top = {_norm_title(s) for s in retrieved_sources[:k]}
    gold = {_norm_title(s) for s in gold_sources}
    return len(top & gold) / len(gold)


def mrr(retrieved_sources, gold_sources):
    """Mean Reciprocal Rank of the first gold source found."""
    if not gold_sources:
        return None
    gold = {_norm_title(s) for s in gold_sources}
    for rank, s in enumerate(retrieved_sources, start=1):
        if _norm_title(s) in gold:
            return 1.0 / rank
    return 0.0


def bertscore_f1(preds, refs, lang="en"):
    """Returns None (rather than raising) when bert-score isn't installed or
    fails to download its backbone model — callers should treat None as
    'metric unavailable', not zero."""
    if not _HAS_BERTSCORE:
        return None
    try:
        model_type = "bert-base-multilingual-cased" if lang != "en" else None
        _, _, F1 = _bertscore_fn(preds, refs, lang=lang, model_type=model_type, verbose=False)
        return float(F1.mean())
    except Exception as e:
        logger.debug(f"BERTScore unavailable: {e}")
        return None


def score_run(response_dict: dict, gold: dict, retrieved_sources_all_candidates=None) -> dict:
    """
    response_dict: output of research.baseline_pipeline.ResearchPipeline.run_baseline()
        {"response", "pruned_evidence", "graph_stats", "token_stats",
         "retrieved_sources", "latency_ms"}
    gold: {"gold_answer": str, "gold_sources": [str, ...], "lang": str}
    retrieved_sources_all_candidates: pre-pruning ranked source list for
        Recall@k / MRR (falls back to response_dict["retrieved_sources"], then
        to the pruned evidence's sources if neither is present).
    """
    pred         = response_dict.get("response", "") or ""
    gold_answer  = gold.get("gold_answer", "") or ""
    gold_sources = gold.get("gold_sources") or []
    evidence     = response_dict.get("pruned_evidence", []) or []
    token_stats  = response_dict.get("token_stats", {}) or {}

    ranked_sources = (
        retrieved_sources_all_candidates
        if retrieved_sources_all_candidates is not None
        else response_dict.get("retrieved_sources")
    )
    if ranked_sources is None:
        ranked_sources = [e.get("source", "") for e in evidence]

    out = {
        "exact_match":         exact_match(pred, gold_answer),
        "f1":                  f1_score(pred, gold_answer),
        "rouge_l":             rouge_l(pred, gold_answer),
        "recall@5":            recall_at_k(ranked_sources, gold_sources, 5),
        "recall@10":           recall_at_k(ranked_sources, gold_sources, 10),
        "mrr":                 mrr(ranked_sources, gold_sources),
        "evidence_density":    evidence_relevance_density(evidence),
        "redundancy_ratio":    redundancy_ratio(evidence),
        "budget_adherence":    token_budget_adherence(token_stats),
        "relevance_per_token": relevance_per_token(evidence, token_stats),
        "context_reduction":   token_stats.get("reduction_ratio", 0.0),
        "latency_ms":          response_dict.get("latency_ms", 0.0),
    }
    bs = bertscore_f1([pred], [gold_answer], lang=gold.get("lang", "en"))
    if bs is not None:
        out["bertscore_f1"] = bs
    return out
