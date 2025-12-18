"""
Text chunking module.
"""

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import config


class TextChunker:
    """Handles splitting documents into chunks."""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        chunks = self.splitter.split_documents(documents)
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
        
        return chunks
    
    def get_chunk_stats(self, chunks: List[Document]) -> dict:
        """Get statistics about chunks."""
        lengths = [len(chunk.page_content) for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(lengths) / len(lengths) if lengths else 0,
            "min_chunk_size": min(lengths) if lengths else 0,
            "max_chunk_size": max(lengths) if lengths else 0,
        }


if __name__ == "__main__":
    from src.document_loader import DocumentLoader
    
    loader = DocumentLoader()
    docs = loader.load_directory()
    
    chunker = TextChunker()
    chunks = chunker.chunk_documents(docs)
    stats = chunker.get_chunk_stats(chunks)
    
    print(f"\nChunk stats: {stats}")
