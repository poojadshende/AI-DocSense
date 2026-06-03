"""
RAG Document Q&A - Backend API
Author: [Your Name]
Stack: FastAPI, LangChain, Azure OpenAI / OpenAI, FAISS
"""
from dotenv import load_dotenv
load_dotenv()
import os
import uuid
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

from rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document Q&A API",
    description="AI-powered document Q&A using RAG pipeline with LangChain & Azure OpenAI",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    top_k: int = 4


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: str
    tokens_used: Optional[int] = None


@app.get("/health")
async def health_check():
    return {"status": "healthy", "pipeline_ready": rag.is_ready()}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a document into the vector store."""
    allowed_types = {".pdf", ".txt", ".docx", ".md"}
    suffix = Path(file.filename).suffix.lower()

    if suffix not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed_types}"
        )

    doc_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{doc_id}{suffix}"

    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        chunk_count = rag.ingest_document(str(file_path), file.filename)
        logger.info(f"Indexed {chunk_count} chunks from {file.filename}")

        return {
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks_indexed": chunk_count,
            "status": "indexed"
        }

    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the indexed documents using RAG."""
    if not rag.is_ready():
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Please upload documents first."
        )

    try:
        result = rag.query(
            question=request.question,
            session_id=request.session_id,
            top_k=request.top_k
        )
        return QueryResponse(**result)

    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/reset")
async def reset_index():
    """Clear all indexed documents."""
    rag.reset()
    return {"status": "reset", "message": "Vector store cleared"}


@app.get("/stats")
async def get_stats():
    """Return pipeline stats."""
    return rag.get_stats()


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
