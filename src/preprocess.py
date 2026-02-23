#src/preprocess.py
import pdfplumber
import os
import re
from pathlib import Path
from unidecode import unidecode  # optional: normalize accented characters

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF, page by page."""
    text = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
    except Exception as e:
        print(f"WARNING: Could not read PDF {pdf_path}: {e}")
    return " ".join(text)

def clean_text(text):
    """Lowercase, remove unwanted chars, normalize accents."""
    text = unidecode(text)  # converts accented letters to ASCII
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-z0-9.,;:!?() ]', '', text)
    return text.strip()

def chunk_text(text, chunk_size=200, overlap=50):
    """Split text into overlapping chunks for better context retention."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = ' '.join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap  # overlap words for context
    return chunks

def process_raw_files(raw_dir, disease_name=None):
    """
    Recursively process .txt and .pdf files from raw_dir.
    Returns a list of tuples: (chunk_text, disease_name)
    """
    chunks_with_meta = []
    raw_path = Path(raw_dir)

    for file_path in raw_path.rglob("*"):
        if file_path.suffix.lower() in [".pdf", ".txt"]:
            print(f"INFO: Processing file: {file_path.name}")
            try:
                if file_path.suffix.lower() == ".pdf":
                    text = extract_text_from_pdf(file_path)
                else:
                    text = file_path.read_text(encoding='utf-8', errors='ignore')

                for chunk in chunk_text(clean_text(text)):
                    chunks_with_meta.append((chunk, disease_name))  # keep disease name for crop inference

            except Exception as e:
                print(f"WARNING: Failed to process {file_path}: {e}")
        else:
            print(f"INFO: Skipping file (not processed): {file_path.name}")

    return chunks_with_meta
