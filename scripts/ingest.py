#!/usr/bin/env python3
"""
CLI Script for RAG Data Ingestion
Crawls websites and ingests them into the vector database
"""
import sys
import argparse
import json
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import RAGPipeline
from src.vector_db import VectorDB

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Ingest websites into RAG knowledge base"
    )
    
    parser.add_argument(
        "urls",
        nargs="+",
        help="Website URLs to crawl"
    )
    
    parser.add_argument(
        "--max-pages",
        type=int,
        default=10,
        help="Maximum pages to crawl per domain (default: 10)"
    )
    
    parser.add_argument(
        "--chunk-method",
        choices=["semantic", "sentence", "paragraph", "character"],
        default="semantic",
        help="Text chunking method (default: semantic)"
    )
    
    parser.add_argument(
        "--output",
        help="Save statistics to JSON file"
    )
    
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing database before ingestion"
    )
    
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("RAG DATA INGESTION PIPELINE")
    logger.info("="*70)
    
    # Clear database if requested
    if args.clear:
        logger.info("Clearing existing database...")
        VectorDB.initialize()
        VectorDB.clear_collection(confirm=True)
    
    # Run ingestion pipeline
    logger.info(f"URLs: {args.urls}")
    logger.info(f"Max pages per domain: {args.max_pages}")
    logger.info(f"Chunking method: {args.chunk_method}")
    
    stats = RAGPipeline.crawl_and_ingest(
        urls=args.urls,
        max_pages_per_domain=args.max_pages,
        chunk_method=args.chunk_method
    )
    
    # Print summary
    logger.info("\n" + "="*70)
    logger.info("INGESTION SUMMARY")
    logger.info("="*70)
    logger.info(f"Crawled pages:        {stats['crawled_pages']}")
    logger.info(f"Cleaned documents:    {stats['cleaned_documents']}")
    logger.info(f"Chunks created:       {stats['chunks_created']}")
    logger.info(f"Chunks embedded:      {stats['chunks_embedded']}")
    logger.info(f"Chunks stored:        {stats['chunks_stored']}")
    
    if stats["errors"]:
        logger.warning(f"Errors encountered: {len(stats['errors'])}")
        for error in stats["errors"]:
            logger.warning(f"  - {error}")
    
    # Save to file if requested
    if args.output:
        with open(args.output, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Statistics saved to {args.output}")
    
    logger.info("="*70)
    logger.info("✓ Ingestion complete!")
    logger.info("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)
