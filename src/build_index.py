import json
import pickle
from pathlib import Path
import faiss # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer # type: ignore
BASE_DIR = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNKS_FILE = (
    BASE_DIR / "data/processed/experiments"
    / f"chunks_{CHUNK_SIZE}_{CHUNK_OVERLAP}.json")
MODEL_FOLDER = MODEL_NAME.split("/")[-1]
INDEX_DIR = (
    BASE_DIR / "data/processed/experiments"
    / f"index_{MODEL_FOLDER}_{CHUNK_SIZE}_{CHUNK_OVERLAP}")
INDEX_DIR.mkdir(parents=True, exist_ok=True)
with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)
print("Total chunks loaded:", len(chunks))
print("Loading embedding model:", MODEL_NAME)
model = SentenceTransformer(MODEL_NAME)
texts = [chunk["content"] for chunk in chunks]
print("Generating embeddings...")
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True)
embeddings = np.asarray(embeddings, dtype="float32")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)
faiss.write_index(
    index,
    str(INDEX_DIR / "kubernetes.index"))
with open(INDEX_DIR / "metadata.pkl", "wb") as f:
    pickle.dump(chunks, f)
model_info = {
    "model_name": MODEL_NAME,
    "embedding_dimension": dimension,
    "total_chunks": len(chunks),
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP}
with open(INDEX_DIR / "model_info.json", "w", encoding="utf-8") as f:
    json.dump(model_info, f, indent=4)
print("\n===== EXPERIMENT FAISS INDEX CREATED =====")
print("Embedding model:", MODEL_NAME)
print("Embedding dimension:", dimension)
print("Chunk size:", CHUNK_SIZE)
print("Chunk overlap:", CHUNK_OVERLAP)
print("Total indexed chunks:", index.ntotal)
print("Index location:", INDEX_DIR)