import os
from dotenv import load_dotenv

# Load variables from .env file at project root (if present)
load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# Where lecture notes are stored
DATA_NOTES_DIR = os.path.join(BASE_DIR, "data", "notes")

# Sentence-transformers embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Where we store precomputed embeddings + metadata
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "data", "chunk_embeddings.npy")
METADATA_PATH = os.path.join(BASE_DIR, "data", "chunk_metadata.pkl")

# LLM configuration (OpenAI example)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
