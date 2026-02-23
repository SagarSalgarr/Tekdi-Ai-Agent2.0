"""
FastAPI main application.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import uvicorn
import logging

from core.rag_service import RAGService
from core.prompts import PersonaRegistry

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Intelligent RAG Service",
    description="Next-generation RAG with agentic intelligence",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG service
rag_service = RAGService()


# Request/Response models
class ChatRequest(BaseModel):
    query: str
    session_id: str = "default"
    filters: Optional[Dict[str, Any]] = None
    persona: str = "assistant"  # Bot persona for routing


class ChatResponse(BaseModel):
    type: str
    data: Dict[str, Any]


class IngestRequest(BaseModel):
    text: str
    metadata: Optional[Dict[str, Any]] = None
    persona: str = "assistant"  # Which persona's index to add to


# API Routes
@app.on_event("startup")
async def startup_event():
    """Initialize service on startup."""
    logger.info("Starting RAG Service...")
    await rag_service.initialize()
    logger.info("RAG Service ready!")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    await rag_service.cleanup()


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Intelligent RAG Service",
        "version": "1.0.0"
    }


@app.get("/personas")
async def list_personas():
    """
    List all available bot personas.
    
    Returns available personalities with their configurations.
    """
    personas = PersonaRegistry.get_all_personas()
    return {
        "personas": [
            {
                "name": p.name,
                "display_name": p.display_name,
                "description": p.description,
                "index_name": p.index_name,
                "tags": p.tags
            }
            for p in personas.values()
        ]
    }


@app.get("/personas/{persona_name}")
async def get_persona_info(persona_name: str):
    """
    Get detailed information about a specific persona.
    """
    persona = PersonaRegistry.get_persona(persona_name)
    if not persona:
        raise HTTPException(status_code=404, detail=f"Persona '{persona_name}' not found")
    
    return {
        "name": persona.name,
        "display_name": persona.display_name,
        "description": persona.description,
        "index_name": persona.index_name,
        "tags": persona.tags,
        "temperature": persona.temperature,
        "max_tokens": persona.max_tokens,
        "enable_clarification": persona.enable_clarification,
        "max_clarification_questions": persona.max_clarification_questions
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint with full RAG pipeline and multi-persona support.
    
    Supports:
    - Intelligent context analysis
    - Cross-questioning for clarity
    - Multi-turn conversations with memory
    - Multiple bot personas (medical, legal, tech support, etc.)
    
    Specify 'persona' to route to different bots with specialized knowledge.
    """
    try:
        result = await rag_service.chat(
            query=request.query,
            session_id=request.session_id,
            filters=request.filters,
            persona=request.persona  # Route to persona-specific index
        )
        
        return ChatResponse(
            type=result["type"],
            data=result
        )
    
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest_document(request: IngestRequest):
    """
    Ingest a document into the knowledge base.
    """
    try:
        chunks_created = await rag_service.ingest_document(
            text=request.text,
            metadata=request.metadata
        )
        
        return {
            "status": "success",
            "chunks_created": chunks_created
        }
    
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """
    Ingest a file (text-based) into the knowledge base.
    """
    try:
        # Read file content
        content = await file.read()
        text = content.decode('utf-8')
        
        chunks_created = await rag_service.ingest_document(
            text=text,
            metadata={"source": file.filename}
        )
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_created": chunks_created
        }
    
    except Exception as e:
        logger.error(f"File ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get service statistics."""
    try:
        stats = await rag_service.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Stats error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/memory/clear/{session_id}")
async def clear_memory(session_id: str):
    """Clear conversation memory for a session."""
    try:
        await rag_service.memory_manager.clear_session(session_id)
        return {"status": "success", "message": f"Cleared memory for session {session_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
