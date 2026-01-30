"""
Configuration module for RAG system
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", str(DATA_DIR / "chroma_db"))

# Ensure directories exist
Path(CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)

# ===== OpenAI Configuration =====
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = "gpt-3.5-turbo"

# ===== Embedding Configuration =====
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = 384  # For all-MiniLM-L6-v2

# ===== Crawler Configuration =====
CRAWLER_TIMEOUT = int(os.getenv("CRAWLER_TIMEOUT", 10))
CRAWLER_USER_AGENT = os.getenv(
    "CRAWLER_USER_AGENT", 
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
)
MAX_PAGES_PER_DOMAIN = int(os.getenv("MAX_PAGES_PER_DOMAIN", 10))

# ===== Text Processing Configuration =====
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

# ===== Retrieval Configuration =====
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 3))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.5))

# ===== API Configuration =====
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
API_DEBUG = os.getenv("API_DEBUG", "False").lower() == "true"

# ===== Vector Database Configuration =====
class VectorDBConfig:
    """Vector database configuration"""
    db_path: str = CHROMA_DB_PATH
    collection_name: str = "rag_knowledge_base"
    persist: bool = True
    
    @classmethod
    def get_config(cls):
        return {
            "path": cls.db_path,
            "collection": cls.collection_name,
            "persist": cls.persist
        }
