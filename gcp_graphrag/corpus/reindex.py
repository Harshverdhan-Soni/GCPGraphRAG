"""
corpus/reindex.py — switches the corpus's active embedding model.

Embedding models produce different-dimension vectors (1024 for bge-m3, 768
for muril/mpnet/mdeberta/indic-bert/clip — see config/model_registry.py), and
the corpus keeps exactly ONE embeddings.npy + FAISS index at a single
dimension (corpus/store.py). So "switch embedding model" cannot be a config
tweak applied to the next query — it means re-encoding every document
currently in the corpus with the new model, then rebuilding the index.

This module is the one place that does that safely: it builds a correctly-
configured embedder for the requested model, re-embeds the whole corpus via
corpus/store.rebuild_embeddings_from_db(), and only marks the switch as
"active" (config/active_state.py) once that has actually succeeded — so a
crash partway through leaves the active-state pointer on the last model that
really is fully indexed, not on a half-finished one.
"""
import logging
from config.settings import PipelineConfig, EmbeddingConfig
from config import model_registry, active_state
from corpus.store import rebuild_embeddings_from_db, get_stats

logger = logging.getLogger(__name__)


def reindex_corpus(embedding_model_id: str, progress_cb=None) -> dict:
    """
    Re-embeds every document currently in the corpus with `embedding_model_id`
    and rebuilds the FAISS index. Returns a summary dict. Raises ValueError
    for an unknown model id (validated up front, before any re-embedding work
    starts, so a typo doesn't burn GPU time before failing).
    """
    dim = model_registry.embedding_dim(embedding_model_id)  # raises if unknown

    stats_before = get_stats()
    n_docs = stats_before.get("total_chunks", 0)

    if progress_cb:
        progress_cb(0, max(n_docs, 1), f"starting reindex to {embedding_model_id} ({dim}-dim)")

    from retrieval.embedder import MultimodalEmbedder
    cfg = PipelineConfig(embedding=EmbeddingConfig(
        text_model=embedding_model_id,
        embedding_dim=dim,
    ))
    embedder = MultimodalEmbedder(cfg)

    n_vectors = rebuild_embeddings_from_db(embedder, progress_cb=progress_cb)

    # Only persist the switch as "active" after the re-embed actually
    # completed without raising — a partial/crashed reindex should NOT be
    # recorded as the new active model.
    state = active_state.set_active_embedding(embedding_model_id, corpus_size=n_vectors)

    logger.info(f"Reindex complete: {n_vectors} vectors now indexed with '{embedding_model_id}' ({dim}-dim)")
    return {
        "embedding_model": embedding_model_id,
        "embedding_dim": dim,
        "vectors_reindexed": n_vectors,
        "active_state": state,
    }
