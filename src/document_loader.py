"""
Document loading module.
Supports: PDF, TXT, MD
"""

import hashlib
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


class DocumentLoader:
    """Handles loading documents from various sources."""

    def __init__(self, documents_path: str = "./documents"):
        self.documents_path = Path(documents_path)
        self.documents_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_file_hash(file_path: str) -> str:
        """Compute SHA256 hash of a file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def load_single_document(self, file_path: str) -> List[Document]:
        """Load a single document based on its extension."""
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension == ".pdf":
            loader = PyPDFLoader(str(path))
        elif extension in [".txt", ".md"]:
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {extension}")

        documents = loader.load()

        # Compute file hash for content-based duplicate detection
        file_hash = self.compute_file_hash(str(path))

        for doc in documents:
            doc.metadata["source"] = str(path.name)
            doc.metadata["file_path"] = str(path)
            doc.metadata["file_hash"] = file_hash

        return documents
    
    def load_directory(self) -> List[Document]:
        """Load all supported documents from the documents directory."""
        all_documents = []
        extensions = [".pdf", ".txt", ".md"]
        
        for extension in extensions:
            files = list(self.documents_path.glob(f"**/*{extension}"))
            
            for file_path in files:
                try:
                    docs = self.load_single_document(str(file_path))
                    all_documents.extend(docs)
                    print(f"✓ Loaded: {file_path.name}")
                except Exception as e:
                    print(f"✗ Error loading {file_path.name}: {e}")
        
        print(f"\nTotal documents loaded: {len(all_documents)}")
        return all_documents
    
    def get_document_stats(self, documents: List[Document]) -> dict:
        """Get statistics about loaded documents."""
        total_chars = sum(len(doc.page_content) for doc in documents)
        sources = set(doc.metadata.get("source", "unknown") for doc in documents)
        
        return {
            "total_documents": len(documents),
            "total_characters": total_chars,
            "unique_sources": len(sources),
            "sources": list(sources),
        }


if __name__ == "__main__":
    loader = DocumentLoader()
    docs = loader.load_directory()
    stats = loader.get_document_stats(docs)
    print(f"\nStats: {stats}")
