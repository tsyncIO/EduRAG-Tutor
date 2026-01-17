"""
Minimal FastAPI application with modern RAG.
Clean, simple, and effective.
"""
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional

from app.rag.chain import rag_chain
from app.config import settings

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Math RAG Chatbot",
    description="Modern RAG-powered math tutor for primary school",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatRequest(BaseModel):
    question: str
    grade: Optional[int] = None

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    context_used: bool
    model: Optional[str] = None
    success: bool
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    version: str
    vector_store_loaded: bool


@app.get("/")
async def root():
    """Serve the frontend."""
    try:
        with open("frontend/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except:
        return HTMLResponse("""
        <html>
            <head><title>Math Chatbot</title></head>
            <body>
                <h1>Math RAG Chatbot</h1>
                <p>Frontend not found. Please check frontend/index.html</p>
                <p>API docs: <a href="/docs">/docs</a></p>
            </body>
        </html>
        """)


@app.get("/health")
async def health():
    """Health check endpoint."""
    # Use the global rag_chain instance instead of creating a new one
    # Creating multiple Chroma connections can cause conflicts
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        vector_store_loaded=rag_chain.retriever.vector_store is not None
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.
    
    Example request:
    {
        "question": "How do I add 27 and 35?",
        "grade": 3
    }
    """
    try:
        logger.info(f"Processing question: {request.question[:50]}...")
        
        # Get response from RAG chain
        result = await rag_chain.answer(
            question=request.question,
            grade=request.grade
        )
        
        # Convert to response model
        return ChatResponse(
            answer=result.get("answer", "Error"),
            sources=result.get("sources", []),
            context_used=result.get("context_used", False),
            model=result.get("model"),
            success=result.get("success", False),
            error=result.get("error")
        )
        
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@app.get("/api")
async def api_info():
    """API information."""
    return {
        "name": "Math RAG Chatbot API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "POST /chat",
            "health": "GET /health",
            "docs": "GET /docs"
        },
        "features": [
            "Curriculum-grounded responses",
            "Hybrid retrieval (dense + sparse)",
            "Query expansion",
            "Step-by-step explanations",
            "Grade filtering"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )