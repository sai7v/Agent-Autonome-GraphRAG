from pydantic_settings import BaseSettings
from pathlib import Path
import os


class Settings(BaseSettings):
    # --- API Keys ---
    GEMINI_API_KEY: str = ""

    # --- Model Configuration ---
    LLM_MODEL: str = "gemini-flash-latest"
    EMBEDDING_MODEL: str = "gemini-embedding-001"

    # --- Chunking Configuration ---
    CHUNK_SIZE: int = 800  # characters per chunk
    CHUNK_OVERLAP: int = 200  # overlap between chunks
    MIN_CHUNK_SIZE: int = 100  # minimum chunk size to keep

    # --- RAG Configuration ---
    TOP_K_BASIC: int = 5  # number of chunks for basic RAG
    TOP_K_GRAPH: int = 8  # number of chunks for GraphRAG
    GRAPH_HOPS: int = 2  # number of hops in graph traversal
    GRAPH_MAX_NEIGHBORS: int = 15  # max neighbors per entity

    # --- Paths ---
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    GRAPH_DIR: Path = DATA_DIR / "graphs"
    CHROMA_DIR: Path = BASE_DIR / "chroma_db"
    FRONTEND_DIR: Path = BASE_DIR / "frontend"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    def setup_dirs(self):
        """Create necessary directories."""
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.GRAPH_DIR.mkdir(parents=True, exist_ok=True)
        self.CHROMA_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.setup_dirs()
