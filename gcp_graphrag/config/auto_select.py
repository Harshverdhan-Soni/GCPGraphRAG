"""
config/auto_select.py — automatic generation-model choice from the query
itself (language + complexity), per the "language + query complexity"
policy chosen for this platform.

Scope note (important): this ONLY selects the generation model, never the
embedding model. The embedding model determines the vector space the whole
corpus is indexed in (config/model_registry.py's dimension-safety rule) — a
query must be encoded with the SAME model the corpus was built with, or
retrieval is meaningless (wrong space) or crashes (dimension mismatch). So
embedding-model choice is corpus-level, one-shot, and requires the reindex
flow in corpus/reindex.py — it cannot vary per query. Generation-model
choice has no such constraint: it only affects the final answer-writing
step, after retrieval has already happened, so it's free to change on every
single request with zero corpus impact. See also recommend_embedding_model()
below for the one-shot, corpus-level equivalent.
"""
import re
import logging
from config.lang_detect import detect_lang, is_indic_script

logger = logging.getLogger(__name__)

# Generation models best suited to Indic-script queries. mBART is listed
# FIRST and is strongly preferred: it decodes with a forced_bos_token_id
# (see generator.py._generate_mbart), which structurally guarantees output
# in the target script. mistral/phi3:mini are Ollama chat models that only
# receive a "Respond in Hindi" instruction in the prompt — they frequently
# ignore it (especially when retrieved evidence is mostly English), which is
# exactly the "asked in Hindi, got English back" failure mode. Those two are
# kept only as a fallback for when mbart isn't pulled/available.
_INDIC_CAPABLE = ["mbart", "phi3:mini", "mistral"]

# Heuristic cues for "this looks like a complex / multi-hop question" —
# deliberately simple and explainable (word count + explicit reasoning
# connectives), not a learned classifier, so the choice is auditable when
# reported in the paper's methodology section.
_MULTI_HOP_CUES = re.compile(
    r"\b(compare|comparison|relationship|difference between|both|"
    r"and then|as well as|before .* after|cause[sd]? of|why did|"
    r"how (does|did) .* (affect|lead to|influence)|multiple|several)\b",
    re.IGNORECASE,
)

SIMPLE_WORD_THRESHOLD = 12    # <= this many words AND no multi-hop cue -> fast model
COMPLEX_WORD_THRESHOLD = 25   # >= this many words OR a multi-hop cue -> reasoning model


def _complexity(query: str) -> str:
    """Returns 'simple', 'medium', or 'complex' from cheap, explainable
    heuristics — word count and explicit multi-hop/reasoning connectives."""
    words = len(query.split())
    has_cue = bool(_MULTI_HOP_CUES.search(query))
    question_marks = query.count("?")

    if has_cue or words >= COMPLEX_WORD_THRESHOLD or question_marks > 1:
        return "complex"
    if words <= SIMPLE_WORD_THRESHOLD:
        return "simple"
    return "medium"


def choose_generation_model(query: str, lang: str = "en",
                             available: list = None) -> dict:
    """
    Returns {"model_id": ..., "reason": ...}. `available` optionally
    restricts the choice to a set of ollama-pulled model ids (pass the
    result of `ollama list` mapped through model_registry ids) so auto-select
    never recommends a model the user hasn't actually pulled; defaults to
    considering every model in the registry.
    """
    from config import model_registry
    candidates = available or model_registry.generation_ids()

    detected_lang = detect_lang(query, lang)
    indic = is_indic_script(query) or detected_lang in ("hi", "bn", "ta", "te", "mr", "gu", "pa", "ur")
    complexity = _complexity(query)

    if indic:
        # Indic-script query: mBART's forced_bos_token_id decoding guarantees
        # output in the target script, so it's the primary pick regardless of
        # complexity — unlike the Ollama chat models below, it can't "decide"
        # to answer in English. Only fall back to a chat model if mbart isn't
        # in the configured/available set, and note that fallback is a
        # best-effort (the model may still ignore the language instruction).
        order = ["mbart"] + (["mistral", "phi3:mini"] if complexity == "complex" else ["phi3:mini", "mistral"])
        for mid in order:
            if mid in candidates:
                if mid == "mbart":
                    return {"model_id": mid, "reason": (
                        f"Indic-script query ({detected_lang}) — mBART's forced-language-token "
                        f"decoding guarantees {detected_lang} output; chat models often ignore "
                        f"language instructions embedded in the prompt"
                    )}
                return {"model_id": mid, "reason": (
                    f"Indic-script query ({detected_lang}), complexity={complexity} — mbart not "
                    f"available, using {mid} as best-effort (may still respond in English)"
                )}
        return {"model_id": "phi3:mini", "reason": f"Indic-script query ({detected_lang}), no configured Indic-capable model found — defaulting"}

    if complexity == "complex":
        for mid in ("deepseek-r1", "mixtral", "mistral"):
            if mid in candidates:
                return {"model_id": mid, "reason": f"complex/multi-hop query ({len(query.split())} words) — reasoning model"}
    elif complexity == "simple":
        for mid in ("phi3:mini", "mistral"):
            if mid in candidates:
                return {"model_id": mid, "reason": f"short factual query ({len(query.split())} words) — fast model"}

    # Medium complexity, or none of the preferred candidates are available.
    for mid in ("mistral", "phi3:mini"):
        if mid in candidates:
            return {"model_id": mid, "reason": f"balanced default (complexity={complexity})"}

    fallback = candidates[0] if candidates else "phi3:mini"
    return {"model_id": fallback, "reason": "no preferred model available — first configured model"}


def recommend_embedding_model(lang_distribution: dict) -> dict:
    """
    One-shot, CORPUS-LEVEL recommendation (not per-query — see module
    docstring). `lang_distribution` is e.g. {"en": 120, "hi": 340, "ta": 12}
    — typically corpus/store stats grouped by the `lang` column. Returns
    {"model_id", "reason"}; the caller decides whether to act on it by
    triggering corpus/reindex.py's switch+reindex flow.
    """
    total = sum(lang_distribution.values()) or 1
    indic_langs = {"hi", "bn", "ta", "te", "mr", "gu", "pa", "ur", "as"}
    indic_count = sum(n for l, n in lang_distribution.items() if l in indic_langs)
    indic_share = indic_count / total

    if indic_share >= 0.6:
        return {"model_id": "muril", "reason": f"{indic_share:.0%} of corpus is Indic-language — MuRIL specialises in 17 Indian languages"}
    if indic_share >= 0.25:
        return {"model_id": "mdeberta", "reason": f"{indic_share:.0%} of corpus is Indic-language, but corpus is still mixed — mDeBERTa-v3 covers 96 languages including Indic scripts without giving up English quality"}
    return {"model_id": "bge-m3", "reason": f"corpus is predominantly non-Indic ({1-indic_share:.0%})— BGE-M3 remains the strongest general multilingual option"}
