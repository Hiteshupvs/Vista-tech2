import json
from pathlib import Path
from collections import Counter
BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data/processed/chunks.json"
with open(FILE_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)
print("\n===== CHUNK QUALITY REPORT =====")
print("Total chunks:", len(chunks))
if not chunks:
    print("No chunks found!")
    raise SystemExit
lengths = [len(chunk["content"]) for chunk in chunks]
print("Total characters:", sum(lengths))
print("Average chunk length:", round(sum(lengths) / len(lengths), 2))
print("Shortest chunk:", min(lengths))
print("Longest chunk:", max(lengths))
print("\n===== MISSING VALUE CHECK =====")
required_fields = [
    "chunk_id",
    "document_title",
    "source",
    "content"]
missing = 0
for chunk in chunks:
    for field in required_fields:
        if not chunk.get(field):
            missing += 1
            break
print("Chunks with missing fields:", missing)
print("\n===== CHUNK ID CHECK =====")
chunk_ids = [chunk["chunk_id"] for chunk in chunks]
duplicate_ids = len(chunk_ids) - len(set(chunk_ids))
print("Duplicate chunk IDs:", duplicate_ids)
print("\n===== DUPLICATE CONTENT CHECK =====")
contents = [chunk["content"] for chunk in chunks]
duplicate_content = len(contents) - len(set(contents))
print("Duplicate chunk contents:", duplicate_content)
print("\n===== CHUNK SIZE CHECK =====")
oversized = sum(1 for length in lengths if length > 1000)
print("Chunks exceeding 1000 characters:", oversized)
short_chunks = sum(1 for length in lengths if length < 200)
print("Chunks below 200 characters:", short_chunks)
print("\n===== SOURCE DISTRIBUTION =====")
source_counts = Counter(
    "Concepts" if "/concepts/" in chunk["source"].replace("\\", "/")
    else "Tasks"
    for chunk in chunks)
for category, count in source_counts.items():
    print(category, ":", count)
print("\n===== SAMPLE CHUNK =====")
print("Chunk ID:", chunks[0]["chunk_id"])
print("Document:", chunks[0]["document_title"])
print("Source:", chunks[0]["source"])
print("Content preview:")
print(chunks[0]["content"][:500])
print("\n===== CHUNK INSPECTION COMPLETED =====")