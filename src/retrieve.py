import pickle
from pathlib import Path
import faiss # type: ignore
from sentence_transformers import SentenceTransformer # type: ignore
BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "data/processed/faiss_index"
INDEX_FILE = INDEX_DIR / "kubernetes.index"
METADATA_FILE = INDEX_DIR / "metadata.pkl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)
print("Loading FAISS index...")
index = faiss.read_index(str(INDEX_FILE))
with open(METADATA_FILE, "rb") as f:
    metadata = pickle.load(f)
print("FAISS index loaded successfully!")
print("Total indexed chunks:", index.ntotal)
def retrieve_documents(question, top_k=5):
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True)
    question_embedding = question_embedding.astype("float32")
    scores, indices = index.search(question_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = metadata[idx]
        results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "title": chunk["document_title"],
            "source": chunk["source"],
            "content": chunk["content"]})
    return results
question = "What are the recommended practices for managing Kubernetes Secrets securely?"
print("\n===== RETRIEVAL RESULTS =====")
print("Question:", question)
results = retrieve_documents(question, top_k=5)
for rank, result in enumerate(results, start=1):
    print(f"\n--- RESULT {rank} ---")
    print("Similarity score:", round(result["score"], 4))
    print("Chunk ID:", result["chunk_id"])
    print("Document:", result["title"])
    print("Source:", result["source"])
    print("Content:")
    print(result["content"])
print("\n===== RETRIEVAL TEST COMPLETED =====")