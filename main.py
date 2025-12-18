from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import app_agent
import os

load_dotenv()

app = FastAPI(
    title="Marketing Research AI Agent",
    description="AI-powered agent for marketing research using RAG with Google Gemini",
    version="1.0.0"
)

class Request(BaseModel):
    """Request model for agent queries."""
    query: str = Field(..., description="The marketing research question to answer")

class DocumentInfo(BaseModel):
    """Information about a retrieved document."""
    content: str
    source: str

class Response(BaseModel):
    """Response model for agent answers."""
    question: str
    answer: str
    source_type: str
    documents: list[DocumentInfo]
    num_documents: int

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "message": "Marketing Research AI Agent is running with Google Gemini",
        "endpoints": {
            "run_agent": "/run-agent (POST)",
            "docs": "/docs"
        }
    }

@app.post("/run-agent", response_model=Response)
async def run_agent(request: Request):
    """Run the AI agent to answer marketing research questions."""
    try:
        print(f"Received query: {request.query}")
        
        # Run the agent
        result = await app_agent.ainvoke({"question": request.query})
        
        # Extract results
        answer = result.get("generation", "No answer generated")
        documents = result.get("documents", [])
        source_type = result.get("source", "unknown")
        
        # Format document info
        doc_info = []
        for doc in documents:
            source = doc.metadata.get("source", "knowledge_base")
            doc_info.append(DocumentInfo(
                content=doc.page_content,
                source=source
            ))
        
        return Response(
            question=request.query,
            answer=answer,
            source_type=source_type,
            documents=doc_info,
            num_documents=len(documents)
        )
    
    except Exception as e:
        print(f"Error processing request: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing your request: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)