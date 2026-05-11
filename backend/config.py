import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Where lecture notes are stored
DATA_NOTES_DIR = os.path.join(BASE_DIR, "data", "notes")

# Sentence-transformers embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Where we store precomputed embeddings + metadata
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "data", "chunk_embeddings.npy")
METADATA_PATH = os.path.join(BASE_DIR, "data", "chunk_metadata.pkl")

# Gemini LLM configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")