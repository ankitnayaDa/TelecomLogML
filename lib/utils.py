import numpy as np
import re
import joblib
import pathlib
import fitz
import sys

#Read PDF
def read_pdf(filepath: str):
    input_dir = pathlib.Path(filepath)
    for pdf_path in input_dir.glob("*.pdf"):
        print(f"Processing: {pdf_path.name}")
        with fitz.open(pdf_path) as doc:
            full_text = ""
            for page in doc:
                full_text += page.get_text()
    cleaned_text = " ".join(full_text.split())
    cleaned_text = lower_replace(cleaned_text)
    print(f"Successfully extracted {len(cleaned_text)} characters.")
    return cleaned_text

def process_in_chunks(text, chunk_size=400, overlap=80):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks

def build_context(results):
    context = []
    for i, r in enumerate(results, 1):
        text = r.payload["page_content"]
        context.append(f"[Chunk {i}]\n{text}")

    return "\n\n".join(context)

def lower_replace(text: str):
    output = text.lower()
    text = re.sub(r'\d{2}-\d{2}-\d{4}, \d{2}:\d{2}', '', text)
    text = re.sub(r'\d+ of \d+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'https?://\S+', '', text)
    output = re.sub(r'\s+', ' ', output).strip()
    return output
