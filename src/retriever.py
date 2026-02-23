# src/retriever.py
import os
import json
import numpy as np
import faiss
from config import EMBEDDING_MODEL_NAME, TOP_K, EMBEDDINGS_DIR, PROCESSED_DATA_DIR
from src.kb_builder import infer_crop
from src.preprocess import process_raw_files

# ---------------- Load embedding model once ----------------
model = None

def get_embedding_model():
    global model
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return model


# ---------------- Document type aliases ----------------
DOC_ALIASES = {
    "overview": ["overview", "definition", "introduction", "intro", "general"],
    "detailed_symptomatology": ["symptom", "sign", "appear", "identify"],
    "biological_and_chemical_control": ["control", "chemical", "spray", "fungicide", "biological"],
    "environmental_conditions_favouring_outbreak": ["environment", "climate", "weather", "rain", "humidity", "conditions"],
    "county_specific_management": ["county", "region", "area", "kenya"],
    "integrated_disease_management": ["integrated", "management", "combined"],
    "farmer_training_and_monitoring": ["farmer", "training", "monitoring"],
    "smallholder_adaptations_and_economic_impact": ["economic", "adaptation", "smallholder", "impact"],
}

# reverse alias map for lookup
def normalize_doc_type(text: str) -> str:
    if not text:
        return None
    text = text.lower()
    for canonical, aliases in DOC_ALIASES.items():
        if any(alias in text for alias in aliases):
            return canonical
    return None


# ---------------- Heuristic router (kept as is) ----------------
def route_query(query: str) -> str:
    return normalize_doc_type(query)


# ---------------- Build FAISS index per disease ----------------
def build_faiss_index_per_disease(raw_dir, crop, rebuild=False):
    """
    Build or load FAISS indexes and embeddings for a given crop,
    but separated by disease. Each disease gets its own FAISS index.
    Returns: dict {disease: (entries, embeddings, faiss_index, index_to_entry)}
    """
    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    disease_indexes = {}

    for disease_dir in os.listdir(raw_dir):
        disease_path = os.path.join(raw_dir, disease_dir)
        if not os.path.isdir(disease_path):
            continue

        disease_name = disease_dir.replace("_", " ")
        if infer_crop(disease_name) != crop:
            continue

        index_path = os.path.join(EMBEDDINGS_DIR, f"faiss_{crop}_{disease_dir}.bin")
        embeddings_path = os.path.join(EMBEDDINGS_DIR, f"embeddings_{crop}_{disease_dir}.npy")
        mapping_path = os.path.join(PROCESSED_DATA_DIR, f"index_to_entry_{crop}_{disease_dir}.json")
        kb_path = os.path.join(PROCESSED_DATA_DIR, f"kb_{crop}_{disease_dir}.json")

        # ---------------- Load existing ----------------
        if not rebuild and os.path.exists(index_path) and os.path.exists(embeddings_path) and os.path.exists(mapping_path):
            print(f"Loading existing FAISS index for {crop} - {disease_name}...")
            with open(mapping_path, "r", encoding="utf-8") as f:
                index_to_entry = {int(k): v for k, v in json.load(f).items()}
            embeddings = np.load(embeddings_path)
            faiss_index = faiss.read_index(index_path)
            with open(kb_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
            disease_indexes[disease_name] = (entries, embeddings, faiss_index, index_to_entry)
            continue

        # ---------------- Rebuild ----------------
        print(f"Building FAISS index for {crop} - {disease_name}...")
        entries = []
        entry_id = 0

        chunks_with_meta = process_raw_files(disease_path, disease_name=disease_name)

        for chunk_text, file_name in chunks_with_meta:
            base_name = os.path.splitext(os.path.basename(file_name))[0]

            # ✅ Fix A: assign doc type from filename OR chunk text OR fallback to base_name
            norm_doc_type = (
                normalize_doc_type(base_name)
                or normalize_doc_type(chunk_text)
                or base_name
            )

            entry = {
                "id": entry_id,
                "text": chunk_text,
                "crop": crop,
                "disease": disease_name,
                "doc_type": norm_doc_type,
            }
            entries.append(entry)
            entry_id += 1

        print(f"INFO: {len(entries)} entries loaded for {disease_name}.")

        # ---------------- Encode entries ----------------
        model = get_embedding_model()
        texts = [e['text'] for e in entries]
        embeddings = model.encode(texts, convert_to_numpy=True, batch_size=32, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')

        # ---------------- Build FAISS ----------------
        dim = embeddings.shape[1]
        faiss_index = faiss.IndexFlatL2(dim)
        faiss_index.add(embeddings)
        print(f"INFO: FAISS index built with {faiss_index.ntotal} vectors.")

        # ---------------- Save ----------------
        np.save(embeddings_path, embeddings)
        faiss.write_index(faiss_index, index_path)
        index_to_entry = {i: e for i, e in enumerate(entries)}
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(index_to_entry, f, ensure_ascii=False, indent=2)
        with open(kb_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
        print(f"Saved FAISS index, embeddings, and mapping for {disease_name}.")

        disease_indexes[disease_name] = (entries, embeddings, faiss_index, index_to_entry)

    return disease_indexes


# ---------------- Retrieve ----------------
def retrieve(query, disease_index, top_k=TOP_K):
    """
    Retrieve from the FAISS index for a single disease.
    disease_index = (entries, embeddings, faiss_index, index_to_entry)
    """
    target_doc_type = route_query(query)

    entries, embeddings, faiss_index, index_to_entry = disease_index

    model = get_embedding_model()
    query_emb = model.encode([query], convert_to_numpy=True).astype('float32')
    D, I = faiss_index.search(query_emb, top_k * 3)  # oversample then filter

    results = []
    filtered = []
    for idx in I[0]:
        entry = index_to_entry.get(int(idx))
        if not entry:
            continue
        if target_doc_type and entry["doc_type"] == target_doc_type:
            filtered.append(entry)
        results.append(entry)

    # ✅ Fix B: prefer filtered if available, otherwise fallback to top semantic hits
    if filtered:
        return filtered[:top_k]
    return results[:top_k]


# ---------------- Main ----------------
if __name__ == "__main__":
    RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "pdfs")
    for crop in ["tomato", "maize", "potato"]:
        build_faiss_index_per_disease(RAW_DIR, crop, rebuild=True)
