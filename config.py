import os
from pathlib import Path

# Base Paths
WORKSPACE_DIR = Path(__file__).resolve().parent
DB_PATH = WORKSPACE_DIR / "son_copilot.db"
CHROMA_DB_DIR = WORKSPACE_DIR / "chroma_db"
UPLOADS_DIR = WORKSPACE_DIR / "uploaded_documents"

# Ensure directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

# LLM & Embedding Config
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"  # Smart model for Supervisor, complex tasks
FAST_GROQ_MODEL = "llama-3.1-8b-instant"     # Fast model for individual agents
EMBEDDINGS_MODEL_NAME = "all-MiniLM-L6-v2"

def get_groq_api_key():
    """Get the Groq API key from environment variable or fallback."""
    return os.environ.get("GROQ_API_KEY", "")
