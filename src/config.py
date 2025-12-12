"""
Configuration file for RAG system.
Centralizes all hyperparameters and settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_documents"
EVAL_SETS_DIR = DATA_DIR / "evaluation_sets"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")  # Optional: if you want to support both

# Document Processing
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
CHUNKING_STRATEGY = "recursive"  # Options: recursive, token, semantic

# Embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions
# Alternative options:
# - "all-mpnet-base-v2"  # 768 dimensions, higher quality
# - "text-embedding-3-small"  # OpenAI
USE_GPU = False  # Set to True if you have CUDA

# Vector Store
VECTOR_STORE_TYPE = "chroma"  # Options: chroma, faiss
COLLECTION_NAME = "rag_documents"
SIMILARITY_METRIC = "cosine"  # Options: cosine, l2, ip

# Retrieval
RETRIEVAL_K = 5  # Number of documents to retrieve
MIN_SIMILARITY_SCORE = 0.3  # Minimum score to include results

# LLM Generation
LLM_PROVIDER = "openai"  # Options: "openai", "anthropic"
LLM_MODEL = "gpt-4o"  # Options: gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo
# For Anthropic: claude-sonnet-4-20250514, claude-opus-4-20250514
LLM_TEMPERATURE = 0.3
MAX_TOKENS = 1000

# Performance
BATCH_SIZE = 32  # For batch embedding
ENABLE_CACHING = True
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR

# Evaluation
EVAL_METRICS = ["precision", "recall", "f1", "mrr", "ndcg"]
EVAL_TOP_K_VALUES = [1, 3, 5, 10]

def validate_config():
    """Validate configuration settings."""
    errors = []
    
    if LLM_PROVIDER == "openai" and not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY not set in environment")
    elif LLM_PROVIDER == "anthropic" and not ANTHROPIC_API_KEY:
        errors.append("ANTHROPIC_API_KEY not set in environment")
    
    if CHUNK_SIZE < 100:
        errors.append(f"CHUNK_SIZE too small: {CHUNK_SIZE}")
    
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        errors.append("CHUNK_OVERLAP must be less than CHUNK_SIZE")
    
    if RETRIEVAL_K < 1:
        errors.append("RETRIEVAL_K must be at least 1")
    
    # Create directories if they don't exist
    for directory in [DATA_DIR, SAMPLE_DOCS_DIR, EVAL_SETS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    
    if errors:
        raise ValueError(f"Configuration errors:\n" + "\n".join(errors))
    
    return True

# Validate on import
if __name__ != "__main__":
    validate_config()