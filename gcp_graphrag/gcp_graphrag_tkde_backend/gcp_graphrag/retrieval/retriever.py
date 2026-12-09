"""
Stage (b) – Initial Candidate Retrieval.

Performs high-recall, top-k approximate nearest-neighbour search
across all indexed modalities.  No coherence or token-budget
constraints are applied at this stage.
"""

import logging
import numpy as np
from retrieval.indexer import FAISSIndexer
from config.settings import PipelineConfig

logger = logging.getLogger(__name__)


class CandidateRetriever:
    """Retrieves the top-k most similar evidence units from the FAISS index."""

    def __init__(self, indexer: FAISSIndexer, config: PipelineConfig):
        self.indexer = indexer
        self.config = config

    def retrieve(self, query_embedding: np.ndarray, top_k: int = None) -> list[dict]:
        """
        Retrieve candidate evidence units for a query embedding.

        Args:
            query_embedding : shape (dim,)
            top_k           : number of candidates (default from config)

        Returns:
            List of evidence dicts with keys:
                id, content, modality, lang, source,
                provenance_score, score
        """
        k = top_k or self.config.retrieval.top_k
        candidates = self.indexer.search(query_embedding, top_k=k)
        logger.debug(f"Retrieved {len(candidates)} candidates.")
        return candidates
