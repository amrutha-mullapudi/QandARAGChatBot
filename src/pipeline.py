"""
RAG Pipeline Module
Orchestrates the entire RAG workflow
"""
import logging
from typing import List, Dict
from src.crawler import WebCrawler
from src.text_cleaner import TextCleaner
from src.chunker import TextChunker
from src.embeddings import EmbeddingGenerator
from src.vector_db import VectorDB
from src.retriever import Retriever
from src.generator import AnswerGenerator
from config.settings import (
    CHUNK_SIZE, CHUNK_OVERLAP, RETRIEVAL_TOP_K, SIMILARITY_THRESHOLD
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Complete RAG pipeline orchestrator
    """
    
    @staticmethod
    def crawl_and_ingest(
        urls: List[str],
        max_pages_per_domain: int = 10,
        chunk_method: str = "semantic"
    ) -> Dict:
        """
        Complete data ingestion pipeline: Crawl → Clean → Chunk → Embed → Store
        
        Args:
            urls: List of website URLs to crawl
            max_pages_per_domain: Max pages to crawl per domain
            chunk_method: Chunking method ('semantic', 'sentence', 'paragraph', 'character')
            
        Returns:
            Statistics about ingested data
        """
        stats = {
            "crawled_pages": 0,
            "cleaned_documents": 0,
            "chunks_created": 0,
            "chunks_embedded": 0,
            "chunks_stored": 0,
            "errors": []
        }
        
        try:
            # ===== STEP 1: CRAWL =====
            logger.info("\n" + "="*60)
            logger.info("STEP 1: CRAWLING WEBSITES")
            logger.info("="*60)
            
            crawler = WebCrawler()
            raw_pages = []
            for url in urls:
                pages = crawler.crawl_website(url, max_pages=max_pages_per_domain)
                raw_pages.extend(pages)
            
            stats["crawled_pages"] = len(raw_pages)
            logger.info(f"✓ Crawled {len(raw_pages)} pages total")
            
            if not raw_pages:
                logger.error("No pages crawled. Aborting pipeline.")
                stats["errors"].append("No pages crawled from provided URLs")
                return stats
            
            # ===== STEP 2: CLEAN =====
            logger.info("\n" + "="*60)
            logger.info("STEP 2: CLEANING TEXT")
            logger.info("="*60)
            
            cleaned_documents = []
            for page in raw_pages:
                try:
                    cleaned_content = TextCleaner.clean_text(page["content"])
                    if cleaned_content.strip():
                        cleaned_documents.append({
                            "url": page["url"],
                            "content": cleaned_content,
                            "id": page["url"]
                        })
                except Exception as e:
                    logger.error(f"Error cleaning {page['url']}: {e}")
                    stats["errors"].append(f"Cleaning error for {page['url']}: {e}")
            
            stats["cleaned_documents"] = len(cleaned_documents)
            logger.info(f"✓ Cleaned {len(cleaned_documents)} documents")
            
            if not cleaned_documents:
                logger.error("No documents after cleaning. Aborting pipeline.")
                stats["errors"].append("No valid content after cleaning")
                return stats
            
            # ===== STEP 3: CHUNK =====
            logger.info("\n" + "="*60)
            logger.info("STEP 3: CHUNKING TEXT")
            logger.info("="*60)
            
            chunks = TextChunker.chunk_documents(
                cleaned_documents,
                chunk_method=chunk_method,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP
            )
            
            stats["chunks_created"] = len(chunks)
            logger.info(f"✓ Created {len(chunks)} chunks")
            
            if not chunks:
                logger.error("No chunks created. Aborting pipeline.")
                stats["errors"].append("Failed to create chunks")
                return stats
            
            # ===== STEP 4: EMBED =====
            logger.info("\n" + "="*60)
            logger.info("STEP 4: GENERATING EMBEDDINGS")
            logger.info("="*60)
            
            chunks_with_embeddings = EmbeddingGenerator.embed_chunks(chunks)
            stats["chunks_embedded"] = len(chunks_with_embeddings)
            logger.info(f"✓ Generated embeddings for {len(chunks_with_embeddings)} chunks")
            
            # ===== STEP 5: STORE =====
            logger.info("\n" + "="*60)
            logger.info("STEP 5: STORING IN VECTOR DATABASE")
            logger.info("="*60)
            
            VectorDB.initialize()
            VectorDB.add_documents(chunks_with_embeddings)
            stats["chunks_stored"] = len(chunks_with_embeddings)
            
            # Get final stats
            db_stats = VectorDB.get_stats()
            logger.info(f"✓ Vector DB stats: {db_stats}")
            
            logger.info("\n" + "="*60)
            logger.info("✓ PIPELINE COMPLETE")
            logger.info("="*60)
            
            return stats
        
        except Exception as e:
            logger.error(f"Fatal error in pipeline: {e}")
            stats["errors"].append(f"Fatal pipeline error: {e}")
            return stats
    
    @staticmethod
    def answer_question(
        question: str,
        top_k: int = RETRIEVAL_TOP_K,
        threshold: float = SIMILARITY_THRESHOLD
    ) -> Dict:
        """
        Answer a question using the RAG pipeline
        
        Args:
            question: User question
            top_k: Number of documents to retrieve
            threshold: Minimum similarity threshold
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        logger.info("\n" + "="*60)
        logger.info("RAG QUESTION ANSWERING")
        logger.info("="*60)
        logger.info(f"Question: {question}")
        
        # Initialize database
        VectorDB.initialize()
        
        # ===== STEP 1: RETRIEVE =====
        logger.info("\nSTEP 1: Retrieving relevant context...")
        retrieval_results = Retriever.retrieve(question, top_k=top_k, threshold=threshold)
        
        if not retrieval_results:
            logger.warning("No relevant documents found")
            context = "No relevant information found in the knowledge base."
            sources = []
        else:
            context = Retriever.format_context(retrieval_results)
            sources = Retriever.get_sources(retrieval_results)
        
        # ===== STEP 2: GENERATE =====
        logger.info("\nSTEP 2: Generating answer...")
        result = AnswerGenerator.generate_with_metadata(question, context, sources)
        
        logger.info("\n" + "="*60)
        logger.info("ANSWER GENERATED")
        logger.info("="*60)
        
        return result
    
    @staticmethod
    def get_statistics() -> Dict:
        """
        Get statistics about the vector database
        
        Returns:
            Statistics dictionary
        """
        VectorDB.initialize()
        return VectorDB.get_stats()
