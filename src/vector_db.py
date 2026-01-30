"""
Vector Database Module
Handles storage and retrieval of embeddings using Chroma
"""
import logging
import chromadb
from typing import List, Dict
from pathlib import Path
from config.settings import CHROMA_DB_PATH, EMBEDDING_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorDB:
    """
    Vector database wrapper using Chroma
    """
    
    _client = None
    _collection = None
    
    @classmethod
    def initialize(cls, db_path: str = CHROMA_DB_PATH, collection_name: str = "rag_knowledge_base"):
        """
        Initialize the vector database
        
        Args:
            db_path: Path to database directory
            collection_name: Name of the collection
        """
        logger.info(f"Initializing Chroma database at {db_path}...")
        
        # Ensure path exists
        Path(db_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize client with persistent storage
        cls._client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        cls._collection = cls._client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": "RAG Knowledge Base",
                "embedding_model": EMBEDDING_MODEL
            }
        )
        
        logger.info(f"✓ Database initialized. Collection: {collection_name}")
        logger.info(f"✓ Current collection has {cls._collection.count()} documents")
    
    @classmethod
    def get_collection(cls):
        """
        Get the collection (initializes if needed)
        
        Returns:
            Chroma collection
        """
        if cls._collection is None:
            cls.initialize()
        return cls._collection
    
    @classmethod
    def add_documents(cls, chunks: List[Dict], batch_size: int = 100):
        """
        Add documents/chunks to the vector database
        
        Args:
            chunks: List of chunk dictionaries with embeddings
            batch_size: Batch size for adding documents
        """
        collection = cls.get_collection()
        
        logger.info(f"Adding {len(chunks)} documents to vector database...")
        
        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            # Prepare data
            ids = [chunk["id"] for chunk in batch]
            embeddings = [chunk["embedding"] for chunk in batch]
            documents = [chunk["text"] for chunk in batch]
            metadatas = [
                {
                    "source_url": chunk.get("source_url", ""),
                    "source_id": chunk.get("source_id", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "size": chunk.get("size", 0),
                    "method": chunk.get("method", "unknown"),
                    "estimated_tokens": chunk.get("estimated_tokens", 0)
                }
                for chunk in batch
            ]
            
            # Add to collection
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            logger.info(f"✓ Added {min(i + batch_size, len(chunks))}/{len(chunks)} documents")
        
        logger.info(f"✓ Total documents in collection: {collection.count()}")
    
    @classmethod
    def search(cls, query_embedding: List[float], top_k: int = 3) -> Dict:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            Search results with documents, distances, and metadata
        """
        collection = cls.get_collection()
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["embeddings", "documents", "metadatas", "distances"]
        )
        
        return results
    
    @classmethod
    def search_with_scores(cls, query_embedding: List[float], top_k: int = 3) -> List[Dict]:
        """
        Search and return formatted results with similarity scores
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of documents with similarity scores
        """
        results = cls.search(query_embedding, top_k)
        
        if not results["documents"] or not results["documents"][0]:
            return []
        
        # Format results
        formatted_results = []
        for doc, distance, metadata in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0]
        ):
            # Chroma returns distances, convert to similarity (0-1)
            # For cosine distance: similarity = 1 - distance (for normalized vectors)
            similarity = 1 - distance
            
            formatted_results.append({
                "document": doc,
                "similarity": similarity,
                "distance": distance,
                "metadata": metadata
            })
        
        # Sort by similarity
        formatted_results.sort(key=lambda x: x["similarity"], reverse=True)
        
        return formatted_results
    
    @classmethod
    def get_stats(cls) -> Dict:
        """
        Get database statistics
        
        Returns:
            Statistics dictionary
        """
        collection = cls.get_collection()
        
        return {
            "collection_name": collection.name,
            "total_documents": collection.count(),
            "embedding_model": EMBEDDING_MODEL
        }
    
    @classmethod
    def clear_collection(cls, confirm: bool = False):
        """
        Clear all documents from collection
        
        Args:
            confirm: Must be True to actually delete
        """
        if not confirm:
            logger.warning("To clear collection, pass confirm=True")
            return
        
        collection = cls.get_collection()
        count = collection.count()
        
        # Get all IDs and delete
        all_docs = collection.get()
        if all_docs["ids"]:
            collection.delete(ids=all_docs["ids"])
            logger.info(f"✓ Cleared {count} documents from collection")
    
    @classmethod
    def delete_by_source(cls, source_id: str):
        """
        Delete all documents from a specific source
        
        Args:
            source_id: Source ID to delete
        """
        collection = cls.get_collection()
        
        # Get all documents with this source
        results = collection.get(
            where={"source_id": source_id}
        )
        
        if results["ids"]:
            collection.delete(ids=results["ids"])
            logger.info(f"✓ Deleted {len(results['ids'])} documents from source {source_id}")


def initialize_vector_db(db_path: str = CHROMA_DB_PATH):
    """
    Convenience function to initialize database
    """
    VectorDB.initialize(db_path)


def add_to_vector_db(chunks: List[Dict]):
    """
    Convenience function to add chunks to database
    """
    VectorDB.add_documents(chunks)


def search_vector_db(query_embedding: List[float], top_k: int = 3) -> List[Dict]:
    """
    Convenience function to search database
    """
    return VectorDB.search_with_scores(query_embedding, top_k)
