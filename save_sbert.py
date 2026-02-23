# save_sbert.py
from sentence_transformers import SentenceTransformer
import os

# Make sure folder exists
os.makedirs('models/sentence_embedding/', exist_ok=True)

# Download and save the model
model = SentenceTransformer('all-MiniLM-L6-v2')
model.save('models/sentence_embedding/all-MiniLM-L6-v2')

print("SBERT model saved locally!")
