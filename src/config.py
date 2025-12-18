"""
Configuration for Ollama-based RAG Chatbot.
Fully offline - no API keys needed!
"""

import os


class Config:
    # Ollama Models
    EMBEDDING_MODEL = "nomic-embed-text"
    LLM_MODEL = "gemma3:12b"
    
    # Document Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Vector Store
    VECTOR_STORE_PATH = "./data/chroma_db"
    COLLECTION_NAME = "documents"
    
    # Retrieval
    TOP_K_RESULTS = 4
    
    # LLM Settings
    TEMPERATURE = 0


config = Config()
