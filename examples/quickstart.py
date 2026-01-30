#!/usr/bin/env python3
"""
Quick Start Example
Demonstrates the RAG system with a simple workflow
"""
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline
from src.vector_db import VectorDB
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    
    logger.info("="*70)
    logger.info("RAG SYSTEM - QUICK START EXAMPLE")
    logger.info("="*70)
    
    # Ingest a website
    logger.info("\n📥 STEP 1: Ingesting a website...")
    logger.info("This will crawl, clean, chunk, embed, and store documents")
    
    # Using Wikipedia as example
    urls = ["https://en.wikipedia.org/wiki/Artificial_intelligence"]
    
    # Note: You can also use other websites
    # urls = ["https://github.com"]
    # urls = ["https://www.python.org"]
    
    stats = RAGPipeline.crawl_and_ingest(
        urls=urls,
        max_pages_per_domain=3, 
        chunk_method="semantic"
    )
    
    logger.info(f"\n✓ Ingestion complete!")
    logger.info(f"  - Crawled: {stats['crawled_pages']} pages")
    logger.info(f"  - Created: {stats['chunks_created']} chunks")
    logger.info(f"  - Stored: {stats['chunks_stored']} chunks")
    
    if stats["errors"]:
        logger.warning(f"  - Errors: {len(stats['errors'])}")
    
    # Query the system
    logger.info("\n" + "="*70)
    logger.info("Querying the system...")
    logger.info("="*70)
    
    # Try multiple questions
    questions = [
        "What is artificial intelligence?",
        "How is AI used in practice?",
        "What are the different types of AI?"
    ]
    
    for question in questions:
        logger.info(f"\n Question: {question}")
        
        try:
            result = RAGPipeline.answer_question(question, top_k=2)
            
            logger.info(f"\n✓ Answer:")
            logger.info(result["answer"])
            
            if result["sources"]:
                logger.info(f"\n📚 Sources:")
                for i, source in enumerate(result["sources"], 1):
                    logger.info(f"  {i}. {source['url']} (relevance: {source['similarity']:.1%})")
        
        except Exception as e:
            logger.error(f"Error: {e}")
    
    #Get statistics
    logger.info("\n" + "="*70)
    logger.info("📊 STEP 3: System Statistics")
    logger.info("="*70)
    
    VectorDB.initialize()
    stats = VectorDB.get_stats()
    
    logger.info(f"Collection: {stats['collection_name']}")
    logger.info(f"Total documents: {stats['total_documents']}")
    logger.info(f"Embedding model: {stats['embedding_model']}")
    
    logger.info("\n" + "="*70)
    logger.info("✓ QUICK START COMPLETE!")
    logger.info("="*70)
    
    logger.info("\nNext steps:")
    logger.info("1. Try the interactive mode: python scripts/query.py -i")
    logger.info("2. Start the API server: python -m uvicorn src.app:app --reload")
    logger.info("3. Ingest your own website: python scripts/ingest.py <url>")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)
