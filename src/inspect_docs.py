import json
from pathlib import Path
from collections import Counter
BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data/processed/documents.json"
with open(FILE_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)
lengths = [len(doc["content"]) for doc in documents]
print("\n===== DATA QUALITY REPORT =====")
print("Total documents:", len(documents))
print("Total characters:", sum(lengths))
print("Average document length:", round(sum(lengths) / len(lengths), 2))
print("Shortest document:", min(lengths))
print("Longest document:", max(lengths))
print("\n===== MISSING VALUE CHECK =====")
missing = 0
for doc in documents:
    if not doc["title"] or not doc["content"] or not doc["source"]:
        missing += 1
print("Documents with missing fields:", missing)
print("\n===== DUPLICATE CHECK =====")
contents = [doc["content"] for doc in documents]
duplicates = len(contents) - len(set(contents))
print("Duplicate documents:", duplicates)
print("\n===== DOCUMENT SOURCE CHECK =====")
sources = Counter(
    "Concepts" if "/concepts/" in doc["source"].replace("\\", "/")
    else "Tasks"
    for doc in documents)
for category, count in sources.items():
    print(category, ":", count)
print("\n===== SAMPLE DOCUMENT =====")
if documents:
    print("Title:", documents[0]["title"])
    print("Source:", documents[0]["source"])
    print("Content preview:")
    print(documents[0]["content"][:500])
else:
    print("No documents found!")
print("\n===== INSPECTION COMPLETED =====")