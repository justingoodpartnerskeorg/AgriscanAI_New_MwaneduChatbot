# src/response_generator.py
from src.retriever import route_query
import random

# ------------------ Greetings ------------------
GREETINGS_INPUTS = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
GREETINGS_RESPONSES = [
    "Hi! How can I help you with your crops today?",
    "Hello! I'm Mwanedu, your agricultural assistant. What would you like to know?",
    "Hey there! Need guidance on crop diseases or management?"
]

def check_greeting(query):
    """Return a greeting response if query is a greeting, else None"""
    if any(word in query.lower() for word in GREETINGS_INPUTS):
        return random.choice(GREETINGS_RESPONSES)
    return None


def generate_response(entries, query, max_length=400):
    """
    Generate a response grounded in retrieved entries.
    Respects retriever's topic routing (via doc_type).
    Includes greetings handling.
    """

    # ------------------ Handle greetings ------------------
    greeting_reply = check_greeting(query)
    if greeting_reply:
        return greeting_reply

    if not entries:
        return "Sorry, I could not find relevant guidance."

    query_lower = query.lower()

    # ------------------ Identify disease from entries ------------------
    target_disease = entries[0].get("disease", "Unknown disease")

    # ------------------ Get target topic from retriever ------------------
    target_doc_type = route_query(query)

    # ------------------ Filter entries by topic ------------------
    if target_doc_type:
        filtered_entries = [e for e in entries if e.get("doc_type") == target_doc_type]
    else:
        filtered_entries = entries

    if not filtered_entries:
        return f"Sorry, no specific {target_doc_type or 'guidance'} found for your query on {target_disease}."

    # ------------------ Take best entry ------------------
    entry_text = filtered_entries[0]["text"]

    # ------------------ Snippet extraction ------------------
    def extract_snippet(text):
        sentences = text.split(". ")
        return ". ".join(sentences[:2])[:max_length].strip() + "..."

    snippet = extract_snippet(entry_text)

    return f"**{target_disease.title()} - {target_doc_type or 'General'}**: {snippet}"
