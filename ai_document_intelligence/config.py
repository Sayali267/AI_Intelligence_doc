"""
Configuration — override any value via environment variables or a .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Directories
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
INDEX_DIR  = Path(os.getenv("INDEX_DIR",  "faiss_index"))

# Chunking
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))

# Retrieval
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# Embedding model (HuggingFace Hub model ID)
EMBED_MODEL = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Generation model (HuggingFace Hub model ID)
GENERATION_MODEL = os.getenv(
    "GENERATION_MODEL",
    "google/flan-t5-base",
)

# Server
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
