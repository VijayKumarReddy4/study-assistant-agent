import pickle
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
    METADATA_PATH,
)

_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
_embeddings = np.load(EMBEDDINGS_PATH)

with open(METADATA_PATH, "rb") as f:
    _chunks: List[Tuple[str, str]] = pickle.load(f)


def retrieve_relevant_chunks(question: str, top_k: int = 5) -> List[Tuple[str, str]]:
    """
    Given a student question, return top_k (chunk_text, source_name)
    that are most similar using cosine similarity.
    """
    q_emb = _model.encode([question])
    q_emb = np.asarray(q_emb, dtype="float32")[0]

    emb_matrix = _embeddings
    emb_norms = np.linalg.norm(emb_matrix, axis=1)
    q_norm = np.linalg.norm(q_emb)

    sims = emb_matrix @ q_emb / (emb_norms * q_norm + 1e-8)

    top_indices = np.argsort(sims)[::-1][:top_k]

    results: List[Tuple[str, str]] = []
    for idx in top_indices:
        text, source = _chunks[int(idx)]
        results.append((text, source))

    return results
