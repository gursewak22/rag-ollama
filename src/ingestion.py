"""
Complete document ingestion pipeline.
"""

from typing import List
from pathlib import Path

from langchain_core.documents import Document

from src.document_loader import DocumentLoader
from src.chunker import TextChunker
from src.vector_store import VectorStore


class IngestionPipeline:
    """End-to-end document ingestion."""
    
    def __init__(
        self,
        documents_path: str = "./documents",
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.loader = DocumentLoader(documents_path)
        self.chunker = TextChunker(chunk_size, chunk_overlap)
        self.vector_store = VectorStore()
    
    def ingest_directory(self, clear_existing: bool = False, skip_duplicates: bool = True) -> dict:
        """Ingest all documents from the documents directory."""
        if clear_existing:
            print("Clearing existing data...")
            try:
                self.vector_store.delete_collection()
            except:
                pass

        print("\n📄 Loading documents...")
        documents = self.loader.load_directory()

        if not documents:
            return {"status": "error", "message": "No documents found"}

        # Filter out duplicates if requested (by content hash)
        if skip_duplicates and not clear_existing:
            existing_hashes = self.vector_store.get_all_file_hashes()
            original_count = len(documents)
            documents = [
                doc for doc in documents
                if doc.metadata.get("file_hash", "") not in existing_hashes
            ]
            skipped_count = original_count - len(documents)
            if skipped_count > 0:
                print(f"⚠️  Skipped {skipped_count} duplicate documents (by content)")

            if not documents:
                return {"status": "info", "message": "All documents already indexed"}

        print("\n✂️  Chunking documents...")
        chunks = self.chunker.chunk_documents(documents)

        print("\n📦 Storing in vector database...")
        self.vector_store.add_documents(chunks)

        stats = {
            "status": "success",
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "collection_stats": self.vector_store.get_collection_stats(),
        }

        print("\n✓ Ingestion complete!")
        print(f"  Documents: {stats['documents_loaded']}")
        print(f"  Chunks: {stats['chunks_created']}")

        return stats
    
    def ingest_file(self, file_path: str, skip_duplicates: bool = True, original_filename: str = None) -> dict:
        """Ingest a single file."""
        print(f"📄 Loading {file_path}...")
        documents = self.loader.load_single_document(file_path)

        if not documents:
            return {
                "status": "error",
                "file": file_path,
                "message": "No documents loaded",
            }

        # Override source with original filename if provided
        if original_filename:
            for doc in documents:
                doc.metadata["source"] = original_filename

        # Check if file already exists (by content hash)
        file_hash = documents[0].metadata.get("file_hash", "")
        if skip_duplicates and file_hash and self.vector_store.hash_exists(file_hash):
            source_name = documents[0].metadata.get("source", "unknown")
            print(f"⚠️  File already exists (duplicate content): {source_name}")
            return {
                "status": "skipped",
                "file": file_path,
                "message": "Duplicate file content already in database",
            }

        print("✂️  Chunking...")
        chunks = self.chunker.chunk_documents(documents)

        print("📦 Storing...")
        self.vector_store.add_documents(chunks)

        return {
            "status": "success",
            "file": file_path,
            "chunks_created": len(chunks),
        }


if __name__ == "__main__":
    print("Running ingestion pipeline...")
    print("Make sure Ollama is running for embeddings!\n")
    
    pipeline = IngestionPipeline()
    results = pipeline.ingest_directory(clear_existing=True)
    print(f"\nResults: {results}")
