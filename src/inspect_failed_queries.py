import json
import pickle
from pathlib import Path
import faiss # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer # type: ignore

# 1. CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_FILE = (
    BASE_DIR / "data" / "processed" /
    "faiss_index" / "kubernetes.index")
METADATA_FILE = (
    BASE_DIR / "data" / "processed" /
    "faiss_index" / "metadata.pkl")
QUESTIONS_FILE = BASE_DIR / "tests" / "test_questions.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CANDIDATE_K = 30
FAILED_IDS = [4, 16]

# 2. LOAD DATA
print("\n========== RETRIEVAL DIAGNOSTICS ==========")
with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)
with open(METADATA_FILE, "rb") as file:
    metadata = pickle.load(file)
index = faiss.read_index(str(INDEX_FILE))
print("Total indexed chunks:", index.ntotal)
print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)
print("Model loaded successfully!")

# 3. NORMALIZE PATHS
def normalize_path(path):
    return str(path).replace("\\", "/").lower()

# 4. INSPECT FAILED QUESTIONS
for question_id in FAILED_IDS:
    item = next(
        q for q in questions
        if q["id"] == question_id)
    question = item["question"]
    expected_source = normalize_path(
        item["expected_source"])
    print("\n" + "=" * 65)
    print("QUESTION ID:", question_id)
    print("QUESTION:", question)
    print("EXPECTED SOURCE:", expected_source)
    print("=" * 65)
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True)
    question_embedding = np.asarray(
        question_embedding,
        dtype="float32")
    scores, indices = index.search(
        question_embedding,
        min(CANDIDATE_K, index.ntotal))
    expected_found = False
    print("\nTOP RETRIEVED CHUNKS:\n")
    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1):
        if idx == -1:
            continue
        chunk = metadata[idx]
        actual_source = normalize_path(
            chunk["source"])
        is_expected = actual_source.endswith(
            expected_source)
        if is_expected:
            expected_found = True
        status = (
            "EXPECTED DOCUMENT"
            if is_expected
            else "")
        print(f"Rank: {rank}")
        print("FAISS score:", round(float(score), 4))
        print("Title:", chunk["document_title"])
        print("Source:", chunk["source"])
        print("Chunk ID:", chunk["chunk_id"])
        print("Status:", status)
        print("Content preview:")
        print(chunk["content"][:250].replace("\n", " "))
        print("-" * 65)
    if expected_found:
        print("\nEXPECTED DOCUMENT FOUND IN TOP 30.")
    else:
        print("\nEXPECTED DOCUMENT NOT FOUND IN TOP 30.")
print("\nDiagnostic inspection completed!")