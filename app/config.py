"""
Minimal configuration for the Math RAG Chatbot.
"""
import os
from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Simple settings with sensible defaults."""
    
    # LiteLLM Configuration
    LITELLM_API_KEY: str = ""  # Set via environment variable
    LITELLM_BASE_URL: str = ""  # Set via environment variable
    LITELLM_MODEL: str = ""  # Set via environment variable
    
    # RAG Configuration
    CHUNK_SIZE: int = 300
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.3
    
    # App Configuration
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Paths
    VECTOR_STORE_PATH: str = "./data/vector_store"
    CURRICULUM_PATH: str = "./data/curriculum"
    
    # Embeddings (local fallback)
    EMBEDDINGS_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    class Config:
        env_file = ".env"


settings = Settings()
