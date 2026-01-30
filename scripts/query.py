#!/usr/bin/env python3
"""
CLI Script for RAG Querying
Ask questions and get answers from the knowledge base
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


def print_answer(result):
    logger.info("\n" + "="*70)
    logger.info("ANSWER")
    logger.info("="*70)
    logger.info(result["answer"])
    
    if result["sources"]:
        logger.info("\n" + "="*70)
        logger.info("SOURCES")
        logger.info("="*70)
        for i, source in enumerate(result["sources"], 1):
            logger.info(f"\n{i}. {source['url']}")
            logger.info(f"   Relevance: {source['similarity']:.2%}")
    else:
        logger.warning("\nNo sources found (knowledge base may be empty)")
    
    logger.info("\n" + "="*70)


def interactive_mode():
    """Interactive Q&A mode"""
    logger.info("RAG Q&A SYSTEM - Interactive Mode")
    logger.info("Type 'exit' or 'quit' to end session")
    logger.info("="*70 + "\n")
    
    # Initialize
    VectorDB.initialize()
    stats = VectorDB.get_stats()
    
    if stats["total_documents"] == 0:
        logger.error("Knowledge base is empty! Please run: python scripts/ingest.py <url>")
        return
    
    logger.info(f"Knowledge base loaded: {stats['total_documents']} documents\n")
    
    while True:
        try:
            question = input("Ask a question (or 'exit'): ").strip()
            
            if question.lower() in ["exit", "quit"]:
                logger.info("Goodbye!")
                break
            
            if not question:
                logger.warning("Please enter a question")
                continue
            
            # Get answer
            result = RAGPipeline.answer_question(question)
            print_answer(result)
        
        except KeyboardInterrupt:
            logger.info("\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def batch_mode(questions_file):
    """Batch Q&A mode from file"""
    logger.info(f"RAG Q&A SYSTEM - Batch Mode (from {questions_file})")
    logger.info("="*70 + "\n")
    
    # Load questions
    with open(questions_file, "r") as f:
        questions = [line.strip() for line in f if line.strip()]
    
    logger.info(f"Loaded {len(questions)} questions\n")
    
    # Initialize
    VectorDB.initialize()
    
    results = []
    
    for i, question in enumerate(questions, 1):
        logger.info(f"\nQuestion {i}/{len(questions)}: {question}")
        
        try:
            result = RAGPipeline.answer_question(question)
            print_answer(result)
            results.append(result)
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            results.append({
                "question": question,
                "answer": f"Error: {e}",
                "sources": []
            })
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Ask questions to RAG Q&A system"
    )
    
    parser.add_argument(
        "question",
        nargs="?",
        help="Single question to ask"
    )
    
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Interactive mode (ask multiple questions)"
    )
    
    parser.add_argument(
        "-b", "--batch",
        help="Batch mode (read questions from file)"
    )
    
    parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=3,
        help="Number of sources to retrieve (default: 3)"
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Save results to JSON file (batch mode only)"
    )
    
    args = parser.parse_args()
    
    # Check database is initialized
    try:
        VectorDB.initialize()
    except Exception as e:
        logger.error(f"Error initializing database: {e}")
        sys.exit(1)
    
    # Single question mode
    if args.question and not args.interactive and not args.batch:
        logger.info("="*70)
        logger.info("RAG Q&A SYSTEM - Single Query")
        logger.info("="*70)
        
        result = RAGPipeline.answer_question(args.question, top_k=args.top_k)
        print_answer(result)
    
    # Batch mode
    elif args.batch:
        results = batch_mode(args.batch)
        
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"\nResults saved to {args.output}")
    
    # Interactive mode
    elif args.interactive or (not args.question and not args.batch):
        interactive_mode()
    
    else:
        parser.print_help()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)
