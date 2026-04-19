"""Central settings loader.

All configuration flows through this one Settings instance. Import `settings`
from anywhere in the codebase — never call os.getenv() directly.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM provider selection
    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-20241022"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Storage
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "scichat_papers"

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # RAG knobs
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    retrieval_top_k: int = 10
    rerank_top_k: int = 3

    # Paths
    papers_dir: str = "data/papers"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
