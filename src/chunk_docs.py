import json
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data/processed/documents.json"
OUTPUT_DIR = BASE_DIR / "data/processed/experiments"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
OUTPUT_FILE = OUTPUT_DIR / f"chunks_{CHUNK_SIZE}_{CHUNK_OVERLAP}.json"
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    documents = json.load(f)
def split_into_chunks(text, chunk_size, overlap):
    chunks = []
    start = 0
    step_size = chunk_size - overlap
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step_size
    return chunks
all_chunks = []
for doc_index, doc in enumerate(documents):
    text_chunks = split_into_chunks(
        doc["content"],
        CHUNK_SIZE,
        CHUNK_OVERLAP)
    for chunk_index, chunk_text in enumerate(text_chunks):
        all_chunks.append({
            "chunk_id": f"doc_{doc_index}_chunk_{chunk_index}",
            "document_title": doc["title"],
            "source": doc["source"],
            "content": chunk_text})
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, indent=4, ensure_ascii=False)
print("\n===== TEXT CHUNKING EXPERIMENT =====")
print("Total documents:", len(documents))
print("Total chunks:", len(all_chunks))
print("Chunk size:", CHUNK_SIZE)
print("Chunk overlap:", CHUNK_OVERLAP)
print("Step size:", CHUNK_SIZE - CHUNK_OVERLAP)
print("Saved to:", OUTPUT_FILE)