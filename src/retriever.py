"""
Retrieval Module
Retrieves relevant context for answering questions
"""
import logging
from typing import List, Dict
from src.embeddings import EmbeddingGenerator
from src.vector_db import VectorDB
from config.settings import RETRIEVAL_TOP_K, SIMILARITY_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant documents for queries
    """
    
    @staticmethod
    def retrieve(query: str, top_k: int = RETRIEVAL_TOP_K, threshold: float = SIMILARITY_THRESHOLD) -> List[Dict]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: User question/query
            top_k: Number of results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of relevant documents with metadata
        """
        logger.info(f"Retrieving context for query: {query[:50]}...")
        
        # Generate query embedding
        query_embedding = EmbeddingGenerator.generate_embedding(query)
        
        # Search in vector database
        results = VectorDB.search_with_scores(query_embedding, top_k * 2)  # Get more candidates
        
        # Filter by threshold
        filtered_results = [
            result for result in results
            if result["similarity"] >= threshold
        ]
        
        # Return top_k after filtering
        final_results = filtered_results[:top_k]
        
        if not final_results:
            logger.warning(f"No documents found with similarity >= {threshold}")
            return []
        
        logger.info(f"✓ Retrieved {len(final_results)} relevant documents")
        
        for i, result in enumerate(final_results, 1):
            logger.info(f"  {i}. Relevance: {result['similarity']:.3f} | {result['document'][:60]}...")
        
        return final_results
    
    @staticmethod
    def format_context(results: List[Dict]) -> str:
        """
        Format retrieved documents into context string for LLM
        
        Args:
            results: Retrieved documents
            
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant information found in the knowledge base."
        
        context_parts = []
        
        for i, result in enumerate(results, 1):
            part = f"[Source {i}: {result['metadata'].get('source_url', 'Unknown')}]\n"
            part += f"(Relevance: {result['similarity']:.2%})\n"
            part += f"{result['document']}\n"
            context_parts.append(part)
        
        return "\n---\n".join(context_parts)
    
    @staticmethod
    def get_sources(results: List[Dict]) -> List[Dict]:
        """
        Extract source information from results
        
        Args:
            results: Retrieved documents
            
        Returns:
            List of source information
        """
        sources = []
        seen_urls = set()
        
        for result in results:
            metadata = result["metadata"]
            source_url = metadata.get("source_url", "")
            
            # Avoid duplicates
            if source_url and source_url not in seen_urls:
                sources.append({
                    "url": source_url,
                    "source_id": metadata.get("source_id", ""),
                    "similarity": result["similarity"]
                })
                seen_urls.add(source_url)
        
        return sources


def retrieve_context(query: str, top_k: int = RETRIEVAL_TOP_K) -> Dict:
    """
    Convenience function to retrieve context for a query
    
    Returns:
        Dictionary with context, sources, and metadata
    """
    results = Retriever.retrieve(query, top_k)
    
    return {
        "results": results,
        "context": Retriever.format_context(results),
        "sources": Retriever.get_sources(results),
        "count": len(results)
    }
