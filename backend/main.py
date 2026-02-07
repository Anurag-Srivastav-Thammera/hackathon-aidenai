from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import sys
import os

# Add core to sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.orchestrator import Orchestrator

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

@app.post("/process-document/")
async def process_document(file: UploadFile = File(...)):
    """
    Processes an uploaded document and returns a structured analysis.
    """
    try:
        contents = await file.read()
        text = contents.decode("utf-8")
        
        orchestrator = Orchestrator()
        result = orchestrator.process_document(text)
        
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

class QuestionRequest(BaseModel):
    document_text: str
    question: str

@app.post("/ask/")
async def ask_question(request: QuestionRequest):
    """
    Answers a question based on the provided document text.
    """
    try:
        orchestrator = Orchestrator()
        answer = orchestrator.ask_question(request.document_text, request.question)
        return JSONResponse(content={"answer": answer})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/")
def read_root():
    return {"message": "AI-Agentic-RAG-Orchestrator is running"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
