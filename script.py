# script.py
import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer  # or whichever embedding model you used
from src.utils import load_kb, load_embeddings, load_faiss_index

# ------------------ Load KB and embeddings ------------------
kb = load_kb()
embeddings = load_embeddings()
dim = embeddings.shape[1]  # dimension of embeddings
index = load_faiss_index(dim)

# ------------------ Embed the query ------------------
query = "potato blight"
model = SentenceTransformer("all-MiniLM-L6-v2")  # match your embedding model
query_emb = model.encode([query])  # returns a 2D array (1 x dim)

# ------------------ Search FAISS ------------------
top_k = 5
D, I = index.search(query_emb.astype("float32"), top_k)

# ------------------ Print results ------------------
print(f"\nTop {top_k} results for query: '{query}'\n")
for rank, idx in enumerate(I[0], start=1):
    entry = kb[idx]
    print(f"{rank}. ID: {entry['id']}, Crop: {entry['crop']}, Disease: {entry['disease']}")
    print(f"   Text snippet: {entry['text'][:200]}...\n")  # show first 200 chars
