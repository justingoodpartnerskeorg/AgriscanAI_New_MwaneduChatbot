# src/run_chatbot.py
import traceback
import os

from src.kb_builder import infer_crop
from src.retriever import build_faiss_index_per_disease, retrieve
from src.metadata_filter import filter_entries
from src.response_generator import generate_response
from src.utils import log_query
from src.db_utils import get_farmer_id_by_username, insert_chat
from config import REGION, GROWTH_STAGE, RAW_DATA_DIR


def infer_disease(user_query, available_diseases):
    """
    Simple heuristic: pick the first disease name that appears in the query.
    """
    q = user_query.lower()
    for disease in available_diseases:
        if disease.replace("_", " ").lower() in q:
            return disease
    # fallback: just pick the first one
    return list(available_diseases)[0]


def main():
    print("Mwanedu Chatbot is ready! (type 'exit' to quit)")
    print("Hi, My name is Mwanedu, your agricultural chatbot, how may I help you today?")

    username = "justin"
    farmer_id = get_farmer_id_by_username(username)

    while True:
        try:
            user_query = input("You: ")
            if user_query.lower() == "exit":
                break

            # --- Log the user message first ---
            insert_chat(farmer_id, topic="user_input", message=user_query, sender="Farmer")

            # --- Determine crop ---
            crop = infer_crop(user_query)
            print(f">>> Detected crop: {crop}")

            # --- Load/build FAISS indices for all diseases of this crop ---
            disease_indices = build_faiss_index_per_disease(RAW_DATA_DIR, crop, rebuild=False)

            # --- Infer disease from the query ---
            disease = infer_disease(user_query, disease_indices.keys())
            print(f">>> Selected disease: {disease}")

            # --- Get the disease-specific FAISS index tuple ---
            disease_index = disease_indices[disease]
            entries, embeddings, faiss_index, index_to_entry = disease_index
            print(f">>> FAISS index loaded for {disease} with {len(entries)} entries")

            # --- Retrieve top-k relevant chunks from FAISS ---
            retrieved_chunks = retrieve(user_query, disease_index)
            print(f">>> Retrieved {len(retrieved_chunks)} chunks from FAISS")

            # --- Disable metadata filtering ---
            filtered_entries = retrieved_chunks
            print(f">>> {len(filtered_entries)} entries kept (no metadata filtering)")

            # --- Generate response ---
            response = generate_response(filtered_entries, user_query)
            print(f"Mwanedu: {response}")

            # --- Log bot response ---
            insert_chat(farmer_id, topic="bot_response", message=response, sender="Bot")

            # --- Optional: legacy logging if needed ---
            log_query(user_query, response)

        except Exception as e:
            print(f"Error processing query: {e}")
            traceback.print_exc()
            print("Please try again.")

if __name__ == "__main__":
    main()
