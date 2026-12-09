"""
config/active_state.py — persists which embedding model the corpus is
CURRENTLY indexed with, plus the default generation model, across restarts.

Why this exists: the corpus (corpus/data/embeddings.npy + faiss.index) is
built with exactly one embedding model at a time (see model_registry.py's
dimension-safety note). Before this file, there was no record of which
model that was — ingestion always instantiated a bare PipelineConfig()
(hardcoded bge-m3), while the query-time ConfigPayload defaulted to
"sentence-transformers", so the "current" embedding model was really just
"whatever the last person who edited a default happened to pick", with no
persisted single source of truth and no way for the server to notice a
mismatch. This file makes "the embedding model the corpus is actually
indexed with" an explicit, persisted fact, and every other module
(server.py's _get_embedder/_build_pipeline, corpus/reindex.py) reads it
instead of re-guessing.
"""
import json
import logging
from pathlib import Path
from config import model_registry

logger = logging.getLogger(__name__)

STATE_PATH = Path("corpus/data/model_state.json")

_DEFAULT_STATE = {
    "embedding_model": "bge-m3",
    "embedding_dim":   1024,
    "generation_model": "mistral",
    "corpus_size_at_switch": 0,
}


def get_active_models() -> dict:
    """Returns {"embedding_model", "embedding_dim", "generation_model",
    "corpus_size_at_switch"}. Falls back to defaults if never set (e.g. a
    fresh install) — matches this project's historical default of bge-m3 +
    mistral, so existing corpora keep working without needing a state file."""
    if not STATE_PATH.exists():
        return dict(_DEFAULT_STATE)
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        merged = dict(_DEFAULT_STATE)
        merged.update(state)
        return merged
    except Exception as e:
        logger.warning(f"Could not read {STATE_PATH} ({e}) — using defaults")
        return dict(_DEFAULT_STATE)


def _write(state: dict):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def set_active_embedding(embedding_model_id: str, corpus_size: int = 0) -> dict:
    """Called once a reindex to `embedding_model_id` has actually completed
    successfully — records both the model id and its real dimension so a
    future mismatch (e.g. someone hand-edits the JSON) is easy to detect."""
    dim = model_registry.embedding_dim(embedding_model_id)
    state = get_active_models()
    state["embedding_model"] = embedding_model_id
    state["embedding_dim"] = dim
    state["corpus_size_at_switch"] = corpus_size
    _write(state)
    logger.info(f"Active embedding model set to '{embedding_model_id}' (dim={dim})")
    return state


def set_active_generation(generation_model_id: str) -> dict:
    state = get_active_models()
    state["generation_model"] = generation_model_id
    _write(state)
    return state
