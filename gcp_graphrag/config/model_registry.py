"""
config/model_registry.py — single source of truth for every embedding and
generation model the platform can switch between.

Why this file exists: before this, model metadata was duplicated three
places (server.py's EMBEDDING_MODELS/GENERATOR_MODELS dicts, the frontend's
ModelSelector.jsx hardcoded lists, and nowhere for the actual per-model
encoder dispatch in retrieval/embedder.py — which is why picking a model in
the UI silently did nothing: the dropdown could send `embedding_model:
"muril"` all the way to EmbeddingConfig.text_model, but the embedder class
never read that field and always ran BGE-M3). Every other module (embedder,
generator, server endpoints, research ablation grid, auto-select) now reads
model facts from here instead of re-hardcoding them.
"""

# ── Embedding models ────────────────────────────────────────────────────────
# `dim` MUST be the real output dimension of the encoder — the corpus keeps
# ONE embeddings.npy + FAISS index at a single dimension, so mixing models
# with different dims in the same corpus corrupts retrieval. Switching the
# active embedding model therefore requires a full re-embed (see
# corpus/reindex.py), not just changing this config in place.
EMBEDDING_MODELS = {
    "bge-m3": {
        "hf_name": "BAAI/bge-m3",
        "backend": "bge",
        "dim": 1024,
        "max_seq_length": 8192,
        "label": "BAAI/bge-m3 — SOTA 100+ langs",
        "desc": "Best multilingual, 1024-dim, 8192 ctx, GPU-accelerated",
        "ram_gb": 2.0,
        "recommended": True,
        "paper": False,
        "gpu": True,
    },
    "muril": {
        "hf_name": "google/muril-base-cased",
        "backend": "muril",
        "dim": 768,
        "max_seq_length": 512,
        "label": "MuRIL (Google) — 17 Indian langs",
        "desc": "17 Indian languages, cross-script transfers",
        "ram_gb": 0.9,
        "recommended": False,
        "paper": False,
        "gpu": True,
    },
    "sentence-transformers": {
        "hf_name": "paraphrase-multilingual-mpnet-base-v2",
        "backend": "sbert",
        "dim": 768,
        "max_seq_length": 512,
        "label": "mpnet-multilingual — 50+ langs",
        "desc": "50+ languages, Windows-reliable, CPU-friendly",
        "ram_gb": 0.4,
        "recommended": False,
        "paper": False,
        "gpu": False,
    },
    "mdeberta": {
        "hf_name": "microsoft/mdeberta-v3-base",
        "backend": "mdeberta",
        "dim": 768,
        "max_seq_length": 512,
        "label": "mDeBERTa-v3 (paper) — 96 langs",
        "desc": "Paper-proposed encoder — 96 languages",
        "ram_gb": 0.9,
        "recommended": False,
        "paper": True,
        "gpu": True,
    },
    "indic-bert": {
        "hf_name": "ai4bharat/indic-bert",
        "backend": "indic_bert",
        "dim": 768,
        "max_seq_length": 512,
        "label": "IndicBERT — 12 Indian scripts",
        "desc": "12 Indian scripts, lightweight",
        "ram_gb": 0.5,
        "recommended": False,
        "paper": False,
        "gpu": True,
    },
    "clip": {
        "hf_name": "openai/clip-vit-large-patch14",
        "backend": "clip_text",
        "dim": 768,
        "max_seq_length": 77,
        "label": "CLIP ViT-L/14 — shared text+image space",
        "desc": "Text encoded into the SAME space as CLIP image vectors — "
                "genuine cross-modal retrieval instead of a text-only space "
                "with images bolted on via a random projection.",
        "ram_gb": 1.5,
        "recommended": False,
        "paper": False,
        "gpu": True,
    },
}

# Models that share a dimension can safely fall back to one another without
# corrupting the corpus. bge-m3 (1024) must NEVER fall back to a 768-dim
# model — that's the one rule the original embedder.py got right and this
# registry preserves it.
_SAME_DIM_FALLBACK = {
    "muril":    "sentence-transformers",
    "mdeberta": "sentence-transformers",
    "indic-bert": "sentence-transformers",
}


def embedding_ids() -> list:
    return list(EMBEDDING_MODELS.keys())


def embedding_info(model_id: str) -> dict:
    if model_id not in EMBEDDING_MODELS:
        raise ValueError(f"Unknown embedding model '{model_id}'. Choose from {embedding_ids()}")
    return EMBEDDING_MODELS[model_id]


def embedding_dim(model_id: str) -> int:
    return embedding_info(model_id)["dim"]


def embedding_fallback(model_id: str) -> str:
    """A same-dimension model to retry with if `model_id`'s own weights fail
    to load/run — never crosses the 1024/768 boundary."""
    return _SAME_DIM_FALLBACK.get(model_id)


# ── Generation models ───────────────────────────────────────────────────────
# backend: "ollama" (served locally via `ollama pull <ollama_name>`),
#          "mbart" (HF seq2seq, run in-process, no Ollama needed),
#          "stub"  (no LLM at all — returns the structured evidence summary).
GENERATION_MODELS = {
    "mistral": {
        "backend": "ollama", "ollama_name": "mistral",
        "context": 8192, "label": "Mistral 7B — 5GB GPU",
        "desc": "High quality, fast on GPU, multilingual",
        "ram_gb": 5, "recommended": True, "paper": False, "gpu": True,
    },
    "llama3": {
        "backend": "ollama", "ollama_name": "llama3",
        "context": 8192, "label": "Llama3 8B — 6GB GPU",
        "desc": "Meta's open model, excellent quality",
        "ram_gb": 6, "recommended": False, "paper": False, "gpu": True,
    },
    "phi3:medium": {
        "backend": "ollama", "ollama_name": "phi3:medium",
        "context": 4096, "label": "Phi3 Medium 14B — 9GB GPU",
        "desc": "14B — needs ~10GB VRAM",
        "ram_gb": 9, "recommended": False, "paper": False, "gpu": True,
    },
    "phi3:mini": {
        "backend": "ollama", "ollama_name": "phi3:mini",
        "context": 3072, "label": "Phi3 Mini 3.8B — 5GB GPU",
        "desc": "Fast, good Hindi support — best default for short factual queries",
        "ram_gb": 5, "recommended": False, "paper": False, "gpu": True,
    },
    "gemma2": {
        "backend": "ollama", "ollama_name": "gemma2",
        "context": 8192, "label": "Gemma2 9B — 6GB GPU",
        "desc": "Google open model, strong reasoning",
        "ram_gb": 6, "recommended": False, "paper": False, "gpu": True,
    },
    "deepseek-r1": {
        "backend": "ollama", "ollama_name": "deepseek-r1",
        "context": 32768, "label": "DeepSeek-R1 — 8GB GPU",
        "desc": "Reasoning model, best for complex/multi-hop queries",
        "ram_gb": 8, "recommended": False, "paper": False, "gpu": True,
    },
    "mixtral": {
        "backend": "ollama", "ollama_name": "mixtral",
        "context": 32768, "label": "Mixtral 8x7B — 26GB CPU",
        "desc": "MoE — massive context, best for complex/multi-hop queries",
        "ram_gb": 26, "recommended": False, "paper": False, "gpu": False,
    },
    "mbart": {
        "backend": "mbart", "hf_name": "facebook/mbart-large-cc25",
        "context": 1020, "label": "mBART (paper) — CPU slow",
        "desc": "Paper-proposed multilingual seq2seq decoder — runs in-process, "
                "no Ollama needed. Hard position limit of 1020 tokens.",
        "ram_gb": 2.4, "recommended": False, "paper": True, "gpu": True,
    },
    "stub": {
        "backend": "stub", "ollama_name": None,
        "context": 4096, "label": "Stub (No LLM) — chunks only",
        "desc": "Shows retrieved chunks, no generation — useful as an explicit "
                "'no-LLM' ablation row",
        "ram_gb": 0, "recommended": False, "paper": False, "gpu": False,
    },
}

PRESETS = [
    {"id": "hp_gpu",   "label": "High Performance",  "embedding": "bge-m3", "generator": "mistral",
     "context": 8192, "ram_gb": 12, "gpu": True, "desc": "SOTA — 64GB + 8GB GPU"},
    {"id": "balanced", "label": "Balanced",          "embedding": "bge-m3", "generator": "phi3:mini",
     "context": 3072, "ram_gb": 8,  "gpu": True, "desc": "Quality + Speed"},
    {"id": "indian",   "label": "Indian Languages",  "embedding": "muril",  "generator": "mistral",
     "context": 8192, "ram_gb": 10, "gpu": True, "desc": "Hindi/Tamil/Telugu"},
    {"id": "paper",    "label": "Paper Baseline",    "embedding": "mdeberta", "generator": "mbart",
     "context": 1020, "ram_gb": 3.3, "gpu": True, "desc": "Exact backbone proposed in the conference paper"},
]

PAPER_BASELINE = {"embedding": "mdeberta", "generation": "mbart",
                  "context": 1020, "note": "Original paper — mDeBERTa + mBART"}


def generation_ids() -> list:
    return list(GENERATION_MODELS.keys())


def generation_info(model_id: str) -> dict:
    if model_id not in GENERATION_MODELS:
        raise ValueError(f"Unknown generation model '{model_id}'. Choose from {generation_ids()}")
    return GENERATION_MODELS[model_id]


def as_api_payload() -> dict:
    """Shape consumed by GET /models/config and the frontend's ModelSelector."""
    return {
        "embedding_models": [
            {"id": mid, "label": info["label"], "name": info["hf_name"], "desc": info["desc"],
             "dim": info["dim"], "ram_gb": info["ram_gb"], "recommended": info["recommended"],
             "paper": info["paper"], "gpu": info["gpu"]}
            for mid, info in EMBEDDING_MODELS.items()
        ],
        "generation_models": [
            {"id": mid, "label": info["label"],
             "name": info.get("ollama_name") or info.get("hf_name") or mid,
             "context": info["context"], "ram_gb": info["ram_gb"], "desc": info["desc"],
             "recommended": info["recommended"], "paper": info["paper"], "gpu": info["gpu"]}
            for mid, info in GENERATION_MODELS.items()
        ],
        "paper_baseline": PAPER_BASELINE,
        "presets": PRESETS,
    }
