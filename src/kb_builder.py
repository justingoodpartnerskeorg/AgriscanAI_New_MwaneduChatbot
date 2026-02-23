# src/kb_builder.py
import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from src.preprocess import process_raw_files # Ensure process_file handles text & PDF chunking
from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EMBEDDINGS_DIR,
    KB_JSON_PATH,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    EMBEDDING_MODEL_NAME
)

def infer_crop(disease_name):
    """Infer crop from disease name string."""
    disease_name_lower = disease_name.lower()
    if "tomato" in disease_name_lower:
        return "tomato"
    elif "maize" in disease_name_lower or "mln" in disease_name_lower:
        return "maize"
    elif "potato" in disease_name_lower:
        return "potato"
    else:
        return "unknown"

def build_kb_per_crop():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

    print("Building knowledge base from raw data...")
    kb_by_crop = {}
    embeddings_by_crop = {}
    faiss_indexes_by_crop = {}

    disease_dirs = [d for d in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, d))]
    entry_id = 0

    for disease_dir in disease_dirs:
        disease_path = os.path.join(RAW_DATA_DIR, disease_dir)
        disease_name = disease_dir.replace("_", " ")
        crop_name = infer_crop(disease_name)

        try:
            chunks_with_meta = process_raw_files(disease_path, disease_name=disease_name)
            if crop_name not in kb_by_crop:
                kb_by_crop[crop_name] = []
            for chunk_text, _ in chunks_with_meta:
                kb_by_crop[crop_name].append({
                    "id": entry_id,
                    "text": chunk_text,
                    "crop": crop_name,
                    "disease": disease_name,
                    "region": ["Kenya"],
                    "growth_stage": ["vegetative"]
                })
                entry_id += 1
        except Exception as e:
            print(f"Warning: failed to process {disease_path}: {e}")

    # Save per-crop KB JSON
    for crop, entries in kb_by_crop.items():
        path = os.path.join(PROCESSED_DATA_DIR, f"kb_{crop}.json")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(entries, f, ensure_ascii=False, indent=4)
        print(f"Saved {crop} KB with {len(entries)} entries at {path}")

    # Build embeddings and FAISS indexes per crop
    # Build embeddings and FAISS indexes per crop
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    for crop, entries in kb_by_crop.items():
        # --- Encode texts ---
        texts = [e['text'] for e in entries]
        embeddings = model.encode(texts, convert_to_numpy=True, batch_size=32, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        embeddings_by_crop[crop] = embeddings
        np.save(os.path.join(EMBEDDINGS_DIR, f"embeddings_{crop}.npy"), embeddings)
        print(f"Saved {crop} embeddings.")

        # --- Build FAISS index ---
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        faiss_indexes_by_crop[crop] = index
        faiss.write_index(index, os.path.join(EMBEDDINGS_DIR, f"faiss_index_{crop}.bin"))
        print(f"Saved {crop} FAISS index.")

        # --- Store mapping from FAISS index ID to full KB entry ---
        index_to_entry = {i: e for i, e in enumerate(entries)}
        # Save mapping to JSON for later retrieval if needed
        mapping_path = os.path.join(PROCESSED_DATA_DIR, f"index_to_entry_{crop}.json")
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(index_to_entry, f, ensure_ascii=False, indent=2)
        print(f"Saved {crop} FAISS index-to-entry mapping with {len(index_to_entry)} entries at {mapping_path}")

    return kb_by_crop, embeddings_by_crop, faiss_indexes_by_crop


if __name__ == "__main__":
    build_kb_per_crop()
