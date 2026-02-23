# src/api.py
from fastapi import FastAPI, APIRouter
from pydantic import BaseModel

from src.retriever import build_faiss_index_per_disease, retrieve
from src.response_generator import generate_response
from src.kb_builder import infer_crop
from config import RAW_DATA_DIR
from src.run_chatbot import infer_disease

# Create FastAPI app
app = FastAPI(
    title="Mwanedu Chatbot API",
    description="API backend for Agriscan/Mwanedu chatbot",
    version="1.0.0",
)

# Create a router for API endpoints
router = APIRouter()

# Define request schema
class QueryRequest(BaseModel):
    text: str

@router.post("/query")
def query_kb(query: QueryRequest):
    crop = infer_crop(query.text)
    disease_indices = build_faiss_index_per_disease(RAW_DATA_DIR, crop, rebuild=False)
    disease = infer_disease(query.text, disease_indices.keys())
    entries, embeddings, faiss_index, index_to_entry = disease_indices[disease]

    retrieved_chunks = retrieve(query.text, (entries, embeddings, faiss_index, index_to_entry))
    response = generate_response(retrieved_chunks, query.text)

    return {
        "answer": response,
        "raw_hits": retrieved_chunks
    }

# Mount router
app.include_router(router, prefix="/api")

# Health check endpoint
@app.get("/")
def root():
    return {"message": "Mwanedu Chatbot API is running 🚀"}
