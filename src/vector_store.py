"""
Vector store module using ChromaDB.
"""

from typing import List
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from src.config import config
from src.embeddings import EmbeddingService


class VectorStore:
    """Manages the ChromaDB vector store."""
    
    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None,
    ):
        self.persist_directory = persist_directory or config.VECTOR_STORE_PATH
        self.collection_name = collection_name or config.COLLECTION_NAME
        self.embedding_service = EmbeddingService()
        self._store = None
    
    @property
    def store(self) -> Chroma:
        """Lazy initialization of vector store."""
        if self._store is None:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_service.embeddings,
                persist_directory=self.persist_directory,
            )
        return self._store
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store."""
        if not documents:
            print("No documents to add.")
            return []
        
        batch_size = 50  # Smaller batches for local processing
        all_ids = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            ids = self.store.add_documents(batch)
            all_ids.extend(ids)
            print(f"Added batch {i // batch_size + 1}: {len(batch)} documents")
        
        print(f"✓ Total documents added: {len(all_ids)}")
        return all_ids
    
    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """Search for similar documents."""
        k = k or config.TOP_K_RESULTS
        return self.store.similarity_search(query, k=k)
    
    def similarity_search_with_scores(self, query: str, k: int = None) -> List[tuple]:
        """Search with relevance scores."""
        k = k or config.TOP_K_RESULTS
        return self.store.similarity_search_with_score(query, k=k)
    
    def delete_collection(self):
        """Delete all documents from the collection."""
        self.store.delete_collection()
        self._store = None
        print(f"✓ Collection '{self.collection_name}' deleted")
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the collection."""
        try:
            collection = self.store._collection
            return {
                "name": self.collection_name,
                "count": collection.count(),
            }
        except:
            return {"name": self.collection_name, "count": 0}

    def get_all_sources(self) -> List[str]:
        """Get a list of all unique source files in the collection."""
        try:
            collection = self.store._collection
            result = collection.get(include=["metadatas"])

            if not result or not result.get("metadatas"):
                return []

            sources = set()
            for metadata in result["metadatas"]:
                if metadata and "source" in metadata:
                    sources.add(metadata["source"])

            return sorted(list(sources))
        except Exception as e:
            print(f"Error getting sources: {e}")
            return []

    def source_exists(self, source_path: str) -> bool:
        """Check if a source file already exists in the collection."""
        try:
            sources = self.get_all_sources()
            return source_path in sources
        except Exception as e:
            print(f"Error checking source existence: {e}")
            return False

    def get_all_file_hashes(self) -> List[str]:
        """Get a list of all file hashes in the collection."""
        try:
            collection = self.store._collection
            result = collection.get(include=["metadatas"])

            if not result or not result.get("metadatas"):
                return []

            hashes = set()
            for metadata in result["metadatas"]:
                if metadata and "file_hash" in metadata:
                    hashes.add(metadata["file_hash"])

            return list(hashes)
        except Exception as e:
            print(f"Error getting file hashes: {e}")
            return []

    def hash_exists(self, file_hash: str) -> bool:
        """Check if a file with this hash already exists in the collection."""
        try:
            hashes = self.get_all_file_hashes()
            return file_hash in hashes
        except Exception as e:
            print(f"Error checking hash existence: {e}")
            return False

    def get_documents_by_source(self, source_path: str, limit: int = 5) -> List[dict]:
        """Get document chunks from a specific source for preview."""
        try:
            collection = self.store._collection
            result = collection.get(include=["metadatas", "documents"])

            if not result or not result.get("ids"):
                return []

            documents = []
            for idx, metadata in enumerate(result["metadatas"]):
                if metadata and metadata.get("source") == source_path:
                    documents.append({
                        "content": result["documents"][idx],
                        "metadata": metadata,
                        "id": result["ids"][idx]
                    })
                    if len(documents) >= limit:
                        break

            return documents
        except Exception as e:
            print(f"Error getting documents by source: {e}")
            return []

    def get_source_info(self, source_path: str) -> dict:
        """Get detailed information about a source file."""
        try:
            collection = self.store._collection
            result = collection.get(include=["metadatas"])

            if not result or not result.get("ids"):
                return {}

            total_chunks = 0
            file_hash = None

            for metadata in result["metadatas"]:
                if metadata and metadata.get("source") == source_path:
                    total_chunks += 1
                    if file_hash is None:
                        file_hash = metadata.get("file_hash", "N/A")

            return {
                "source": source_path,
                "total_chunks": total_chunks,
                "file_hash": file_hash,
            }
        except Exception as e:
            print(f"Error getting source info: {e}")
            return {}

    def delete_by_source(self, source_path: str) -> int:
        """Delete all documents from a specific source file."""
        try:
            collection = self.store._collection
            result = collection.get(include=["metadatas"])

            if not result or not result.get("ids"):
                return 0

            ids_to_delete = []
            for idx, metadata in enumerate(result["metadatas"]):
                if metadata and metadata.get("source") == source_path:
                    ids_to_delete.append(result["ids"][idx])

            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
                print(f"✓ Deleted {len(ids_to_delete)} chunks from '{source_path}'")
                return len(ids_to_delete)
            else:
                print(f"No documents found for source: {source_path}")
                return 0
        except Exception as e:
            print(f"Error deleting documents: {e}")
            raise


if __name__ == "__main__":
    print("Testing vector store...")
    store = VectorStore()
    print(f"Stats: {store.get_collection_stats()}")
