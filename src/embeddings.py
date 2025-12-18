"""
Embedding service using Ollama (local, offline).
"""

from typing import List
from langchain_ollama import OllamaEmbeddings
from src.config import config


class EmbeddingService:
    """Handles text to vector conversion using Ollama."""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self._embeddings = None
    
    @property
    def embeddings(self):
        """Lazy initialization of embedding model."""
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(model=self.model_name)
        return self._embeddings
    
    def embed_text(self, text: str) -> List[float]:
        """Embed a single text string."""
        return self.embeddings.embed_query(text)
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple text strings."""
        return self.embeddings.embed_documents(texts)
    
    # LangChain compatibility
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embed_texts(texts)
    
    def embed_query(self, text: str) -> List[float]:
        return self.embed_text(text)


if __name__ == "__main__":
    print("Testing Ollama embedding service...")
    print("Make sure Ollama is running: ollama serve")
    print(f"Model: {config.EMBEDDING_MODEL}")
    
    service = EmbeddingService()
    result = service.embed_text("Hello world")
    print(f"Embedding dimension: {len(result)}")
    print("Success!")
