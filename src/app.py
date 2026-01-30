"""
FastAPI Application
RESTful API for RAG Q&A System
"""
import logging
from typing import List
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from src.pipeline import RAGPipeline
from src.vector_db import VectorDB
from config.settings import API_DEBUG, LLM_MODEL, RETRIEVAL_TOP_K

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RAG Q&A Support Bot",
    description="Retrieval Augmented Generation based Q&A system",
    version="1.0.0"
)

# ===== Request/Response Models =====

class IngestRequest(BaseModel):
    """Request model for data ingestion"""
    urls: List[str] = Field(..., description="List of website URLs to crawl")
    max_pages_per_domain: int = Field(default=10, description="Maximum pages to crawl per domain")
    chunk_method: str = Field(default="semantic", description="Chunking method")


class IngestResponse(BaseModel):
    """Response model for ingestion"""
    status: str
    crawled_pages: int
    cleaned_documents: int
    chunks_created: int
    chunks_embedded: int
    chunks_stored: int
    errors: List[str] = []


class QuestionRequest(BaseModel):
    """Request model for asking questions"""
    question: str = Field(..., description="User question")
    top_k: int = Field(default=RETRIEVAL_TOP_K, description="Number of sources to retrieve")


class SourceInfo(BaseModel):
    """Source information"""
    url: str
    similarity: float


class QuestionResponse(BaseModel):
    """Response model for questions"""
    answer: str
    sources: List[SourceInfo]
    question: str
    context_used: bool
    model: str


class StatsResponse(BaseModel):
    """Response model for statistics"""
    collection_name: str
    total_documents: int
    embedding_model: str


# ===== API Endpoints =====

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "RAG Q&A Support Bot API",
        "version": "1.0.0",
        "endpoints": {
            "ingest": "POST /api/ingest",
            "ask": "POST /api/ask",
            "stats": "GET /api/stats"
        }
    }


@app.post("/api/ingest", response_model=IngestResponse, tags=["Data Ingestion"])
async def ingest_documents(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Crawl websites, clean, chunk, embed, and store documents in vector database
    
    This is a CPU/Memory intensive operation that processes all documents.
    """
    logger.info(f"Received ingest request for {len(request.urls)} URLs")
    
    try:
        # Run pipeline
        stats = RAGPipeline.crawl_and_ingest(
            urls=request.urls,
            max_pages_per_domain=request.max_pages_per_domain,
            chunk_method=request.chunk_method
        )
        
        response = IngestResponse(
            status="success" if not stats["errors"] else "completed_with_errors",
            crawled_pages=stats["crawled_pages"],
            cleaned_documents=stats["cleaned_documents"],
            chunks_created=stats["chunks_created"],
            chunks_embedded=stats["chunks_embedded"],
            chunks_stored=stats["chunks_stored"],
            errors=stats["errors"]
        )
        
        return response
    
    except Exception as e:
        logger.error(f"Error during ingestion: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/api/ask", response_model=QuestionResponse, tags=["Question Answering"])
async def ask_question(request: QuestionRequest):
    """
    Ask a question and get an answer based on crawled content
    
    The answer is generated using the context from the most relevant documents.
    """
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        # Check if vector DB has data
        VectorDB.initialize()
        stats = VectorDB.get_stats()
        
        if stats["total_documents"] == 0:
            raise HTTPException(
                status_code=400,
                detail="No documents in knowledge base. Please ingest data first using /api/ingest"
            )
        
        # Get answer from RAG pipeline
        result = RAGPipeline.answer_question(
            question=request.question,
            top_k=request.top_k
        )
        
        # Format response
        sources = [
            SourceInfo(
                url=source["url"],
                similarity=source["similarity"]
            )
            for source in result["sources"]
        ]
        
        response = QuestionResponse(
            answer=result["answer"],
            sources=sources,
            question=request.question,
            context_used=result["context_used"],
            model=LLM_MODEL
        )
        
        return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error answering question: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")


@app.get("/api/stats", response_model=StatsResponse, tags=["Statistics"])
async def get_statistics():
    """
    Get statistics about the knowledge base
    """
    try:
        VectorDB.initialize()
        stats = RAGPipeline.get_statistics()
        
        return StatsResponse(
            collection_name=stats["collection_name"],
            total_documents=stats["total_documents"],
            embedding_model=stats["embedding_model"]
        )
    
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting statistics: {str(e)}")


@app.post("/api/clear", tags=["Admin"])
async def clear_database():
    """
    Clear all documents from the vector database
    
    WARNING: This action is permanent!
    """
    try:
        VectorDB.initialize()
        VectorDB.clear_collection(confirm=True)
        
        return {
            "status": "success",
            "message": "Database cleared successfully"
        }
    
    except Exception as e:
        logger.error(f"Error clearing database: {e}")
        raise HTTPException(status_code=500, detail=f"Error clearing database: {str(e)}")


@app.get("/api/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint
    """
    try:
        VectorDB.initialize()
        stats = VectorDB.get_stats()
        
        return {
            "status": "healthy",
            "documents_in_db": stats["total_documents"],
            "embedding_model": stats["embedding_model"]
        }
    
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


# ===== Error Handlers =====

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler"""
    logger.error(f"HTTP Exception: {exc.detail}")
    return {
        "error": exc.detail,
        "status_code": exc.status_code
    }


if __name__ == "__main__":
    import uvicorn
    from config.settings import API_HOST, API_PORT
    
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        log_level="info",
        reload=API_DEBUG
    )
