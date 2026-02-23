# src/utils.py
import os
import json
import numpy as np
import logging
import faiss
from config import KB_JSON_PATH, EMBEDDINGS_PATH, FAISS_INDEX_PATH, LOG_FILE

# ------------------ Ensure log folder exists ------------------
log_dir = os.path.dirname(LOG_FILE)
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# ------------------ Logging ------------------
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def log_query(query, response):
    logging.info(f"Query: {query}")
    logging.info(f"Response: {response}")

# ------------------ Load KB ------------------
def load_kb():
    with open(KB_JSON_PATH, 'r', encoding='utf-8') as f:
        kb = json.load(f)
    return kb

# ------------------ Load Embeddings ------------------
def load_embeddings():
    embeddings = np.load(EMBEDDINGS_PATH)
    return embeddings

# ------------------ Load FAISS Index ------------------
def load_faiss_index(dim):
    index = faiss.IndexFlatL2(dim)
    index = faiss.read_index(FAISS_INDEX_PATH)
    return index
