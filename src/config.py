# config.py
# Configuration file for Mwanedu Chatbot
import os

DATA_DIR = "data/"  # relative to project root (C:\Users\gp\MwaneduChatbotModel)
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw", "pdfs")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")

TOP_K = 3  # Number of top knowledge base entries to retrieve
REGION = "Kenya"  # Default user region (can be dynamic)
CROP = "tomato"
GROWTH_STAGE = "vegetative"

# Models
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENERATIVE_MODEL_NAME = "google/flan-t5-small"

# File paths
KB_JSON_PATH = f"{PROCESSED_DATA_DIR}knowledge_base.json"
EMBEDDINGS_PATH = f"{EMBEDDINGS_DIR}kb_embeddings.npy"
FAISS_INDEX_PATH = f"{EMBEDDINGS_DIR}faiss_index.bin"
LOG_FILE = "logs/chatbot_logs.log"
