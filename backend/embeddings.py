import os
import pickle
from typing import List, Tuple

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from .config import (
    DATA_NOTES_DIR,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_PATH,
    METADATA_PATH,
)


def load_notes_text() -> List[Tuple[str, str]]:
    """
    Read all .txt and .pdf files from DATA_NOTES_DIR and return a list of
    (chunk_text, source_name).
    """
    chunks: List[Tuple[str, str]] = []

    if not os.path.isdir(DATA_NOTES_DIR):
        raise RuntimeError(f"Notes directory does not exist: {DATA_NOTES_DIR}")

    for root, _, files in os.walk(DATA_NOTES_DIR):
        for fname in files:
            path = os.path.join(root, fname)
            lower = fname.lower()

            if lower.endswith(".txt"):
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            elif lower.endswith(".pdf"):
                reader = PdfReader(path)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            else:
                continue

            # Very simple chunking by blank lines
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

            for i, para in enumerate(paragraphs):
                if len(para) < 150:
                    continue
                source = f"{fname} (chunk {i})"
                chunks.append((para, source))

    return chunks


def build_and_save_embeddings() -> None:
    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)

    chunks = load_notes_text()
    if not chunks:
        raise RuntimeError(
            f"No usable text chunks found in {DATA_NOTES_DIR}. "
            "Add some .txt or .pdf notes first."
        )

    texts = [c[0] for c in chunks]

    print(f"Loaded {len(texts)} chunks from notes. Building embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    np.save(EMBEDDINGS_PATH, embeddings)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Saved embeddings to {EMBEDDINGS_PATH}")
    print(f"Saved metadata to {METADATA_PATH}")


if __name__ == "__main__":
    build_and_save_embeddings()
