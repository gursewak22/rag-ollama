"""
Retrieval module.
"""

from typing import List, Tuple
from langchain_core.documents import Document

from src.vector_store import VectorStore
from src.config import config


class Retriever:
    """Retrieves relevant documents for queries."""
    
    def __init__(self, top_k: int = None):
        self.vector_store = VectorStore()
        self.top_k = top_k or config.TOP_K_RESULTS
    
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        """Retrieve relevant documents for a query."""
        k = k or self.top_k
        return self.vector_store.similarity_search(query, k=k)
    
    def retrieve_with_scores(
        self,
        query: str,
        k: int = None,
    ) -> List[Tuple[Document, float]]:
        """Retrieve documents with relevance scores."""
        k = k or self.top_k
        return self.vector_store.similarity_search_with_scores(query, k=k)
    
    def format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents as context string."""
        if not documents:
            return "No relevant context found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            context_parts.append(
                f"[Source {i}: {source}]\n{doc.page_content}"
            )
        
        return "\n\n---\n\n".join(context_parts)
    
    def get_context_for_query(self, query: str) -> Tuple[str, List[Document]]:
        """Get formatted context and source documents for a query."""
        documents = self.retrieve(query)
        context = self.format_context(documents)
        return context, documents


if __name__ == "__main__":
    retriever = Retriever()
    
    query = "What is this document about?"
    context, docs = retriever.get_context_for_query(query)
    
    print(f"Query: {query}")
    print(f"\nRetrieved {len(docs)} documents")
    print(f"\nContext preview:\n{context[:500]}...")
