import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_PATH = DATA_DIR / "amostra.txt"
CORPUS_DIR = DATA_DIR / "corpus"
GRAPH_DIR = DATA_DIR / "grafo"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
EXTRACTION_MODEL = os.environ.get("EXTRACTION_MODEL", "qwen3:8b")
LLM_PRIMARY = os.environ.get("LLM_PRIMARY", "ollama_chat/qwen3:1.7b")
LLM_FALLBACK = os.environ.get("LLM_FALLBACK", "ollama_chat/qwen3:8b")

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://rag:rag@127.0.0.1:5433/rag",
)

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "ragragrag")
