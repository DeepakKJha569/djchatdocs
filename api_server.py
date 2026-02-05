"""
REST API for Chat With Your Docs
================================
FastAPI-based production-ready API server.

Run with:
    cd src
    uvicorn api_server:app --reload

Or:
    python api_server.py

Author:- Deepak K Jha
"""

import os
import sys
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_system import RAGSystem, RAGConfig


# ═══════════════════════════════════════════════════════════════
# REQUEST/RESPONSE MODELS
# ═══════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: Optional[int] = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    success: bool
    answer: Optional[str] = None
    sources: List[str] = []
    chunks: int = 0
    quality: Optional[float] = None
    error: Optional[str] = None


class IngestResponse(BaseModel):
    success: bool
    processed: int
    chunks: int
    failed: List[str] = []


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    chunks: int


# ═══════════════════════════════════════════════════════════════
# APP SETUP
# ═══════════════════════════════════════════════════════════════

app = FastAPI(
    title="Chat With Your Docs API",
    description="RAG-based document Q&A system",
    version="1.0.0"
)

# CORS - Allow all origins (configure for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG system instance
rag: Optional[RAGSystem] = None


# ═══════════════════════════════════════════════════════════════
# STARTUP & SHUTDOWN
# ═══════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    """Initialize RAG system when server starts."""
    global rag
    print("Starting RAG System...")
    
    config = RAGConfig(
        chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
        top_k=int(os.getenv("TOP_K", "5")),
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-4-20250514"),
        vector_db_path=os.getenv("VECTOR_DB_PATH", "./chroma_db")
    )
    
    try:
        rag = RAGSystem(config)
        print("RAG System initialized successfully!")
    except Exception as e:
        print(f"Error initializing RAG System: {e}")
        raise


@app.on_event("shutdown")
async def shutdown():
    """Cleanup on shutdown."""
    print("Shutting down RAG System...")


# ═══════════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Chat With Your Docs API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow().isoformat(),
        chunks=rag.store.count()
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(files: List[UploadFile] = File(...)):
    """
    Upload and ingest documents.
    
    Supported formats: .pdf, .docx, .txt, .md, .html
    """
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    # Create temp directory for uploads
    temp_dir = tempfile.mkdtemp()
    paths = []
    
    try:
        # Save uploaded files
        for f in files:
            if not f.filename:
                continue
                
            ext = Path(f.filename).suffix.lower()
            if ext not in ['.pdf', '.docx', '.txt', '.md', '.html', '.htm']:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Unsupported file type: {ext}. Supported: .pdf, .docx, .txt, .md, .html"
                )
            
            file_path = os.path.join(temp_dir, f.filename)
            content = await f.read()
            
            with open(file_path, 'wb') as out:
                out.write(content)
            
            paths.append(file_path)
        
        if not paths:
            raise HTTPException(status_code=400, detail="No valid files to process")
        
        # Ingest documents
        result = rag.ingest(paths)
        
        return IngestResponse(
            success=True,
            processed=len(result["ok"]),
            chunks=result["chunks"],
            failed=[f["file"] for f in result["fail"]]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")
    finally:
        # Cleanup temp files
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """
    Query the document collection.
    
    Returns an answer based on the ingested documents.
    """
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        result = rag.query(req.question, req.top_k)
        
        return QueryResponse(
            success=result.get("success", False),
            answer=result.get("answer"),
            sources=result.get("sources", []),
            chunks=result.get("chunks", 0),
            quality=result.get("quality"),
            error=result.get("error")
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


@app.get("/stats")
async def stats() -> Dict:
    """Get system statistics."""
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    return rag.stats()


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 50)
    print("  Chat With Your Docs - API Server")
    print("=" * 50)
    print("\nStarting server at http://localhost:8000")
    print("API Docs available at http://localhost:8000/docs\n")
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
