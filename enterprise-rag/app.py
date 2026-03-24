"""
FastAPI Application for Enterprise RAG System
Provides HTTP endpoints for policy queries
"""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from rag import initialize_rag, get_rag_system

# Configure logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Global RAG system
rag_system = None


# Pydantic models
class QueryRequest(BaseModel):
    """Query request model"""
    query: str


class QueryResponse(BaseModel):
    """Query response model"""
    query: str
    answer: str
    sources: list = []


class HealthCheckResponse(BaseModel):
    """Health check response model"""
    status: str
    message: str


# Lifespan context manager for FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage RAG system lifecycle
    Initialize on startup, cleanup on shutdown
    """
    global rag_system

    # Startup
    logger.info("Starting Enterprise RAG API...")
    try:
        rag_system = initialize_rag(data_file="data.txt", rebuild_index=False)
        logger.info("RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {str(e)}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down Enterprise RAG API...")


# Create FastAPI app
app = FastAPI(
    title="Enterprise RAG API",
    description="Retrieval-Augmented Generation system for enterprise policies",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint

    Returns:
        Health status
    """
    return HealthCheckResponse(
        status="healthy",
        message="Enterprise RAG API is running"
    )


@app.get("/ask", response_model=QueryResponse)
async def ask_question(q: str = Query(..., description="Policy question")):
    """
    Ask a policy question

    Args:
        q: Question about enterprise policies

    Returns:
        Answer with source documents
    """
    if not q or len(q.strip()) == 0:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if len(q) > 1000:
        raise HTTPException(status_code=400, detail="Query is too long (max 1000 characters)")

    try:
        logger.info(f"Processing query: {q[:50]}...")

        # Get RAG system
        rag = get_rag_system()

        # Generate answer with sources
        result = rag.get_answer_with_sources(q, top_k=3)

        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result["sources"]
        )

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.post("/ask", response_model=QueryResponse)
async def ask_question_post(request: QueryRequest):
    """
    Ask a policy question (POST endpoint)

    Args:
        request: Query request object

    Returns:
        Answer with source documents
    """
    if not request.query or len(request.query.strip()) == 0:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if len(request.query) > 1000:
        raise HTTPException(status_code=400, detail="Query is too long (max 1000 characters)")

    try:
        logger.info(f"Processing POST query: {request.query[:50]}...")

        # Get RAG system
        rag = get_rag_system()

        # Generate answer with sources
        result = rag.get_answer_with_sources(request.query, top_k=3)

        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result["sources"]
        )

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/search")
async def search(q: str = Query(..., description="Search query")):
    """
    Search for relevant documents

    Args:
        q: Search query

    Returns:
        Relevant documents with similarity scores
    """
    if not q or len(q.strip()) == 0:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        logger.info(f"Searching for: {q[:50]}...")

        # Get RAG system
        rag = get_rag_system()

        # Search
        results = rag.search(q, k=5)

        return {
            "query": q,
            "results": [
                {
                    "text": doc[:100] + "...",
                    "similarity_score": float(distance),
                    "full_text": doc
                }
                for doc, distance in results
            ]
        }

    except Exception as e:
        logger.error(f"Error searching: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error searching: {str(e)}"
        )


@app.get("/info")
async def get_info():
    """
    Get system information

    Returns:
        System info including number of loaded documents
    """
    try:
        rag = get_rag_system()

        return {
            "status": "running",
            "documents_loaded": len(rag.documents),
            "index_built": rag.index is not None,
            "api_version": "1.0.0",
            "deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT", "unknown")
        }

    except Exception as e:
        logger.error(f"Error getting info: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting system info: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """
    Global exception handler

    Args:
        request: Request object
        exc: Exception

    Returns:
        Error response
    """
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn

    # Run the app
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )