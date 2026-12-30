import csv
import json
import pickle
from pathlib import Path
import faiss # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder # type: ignore

# 1. PROJECT CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent.parent
EXPERIMENT_DIR = BASE_DIR / "data" / "processed" / "experiments"
QUESTIONS_FILE = BASE_DIR / "tests" / "test_questions.json"
RESULTS_DIR = BASE_DIR / "results" / "experiments"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 30
EXPERIMENTS = [
    {
        "name": "E1",
        "chunk_size": 1000,
        "overlap": 200
    },
    {
        "name": "E2",
        "chunk_size": 500,
        "overlap": 100
    }
    ]
# 2. LOAD QUESTIONS AND MODELS
print("\n========== CHUNKING EXPERIMENT EVALUATION ==========")
with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)
print("Total evaluation questions:", len(questions))
print("\nLoading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print("\nLoading Cross-Encoder...")
reranker_model = CrossEncoder(RERANKER_MODEL)
print("\nModels loaded successfully!")

# 3. NORMALIZE SOURCE PATHS
def normalize_path(path):
    return str(path).replace("\\", "/").lower()

# 4. REMOVE DUPLICATE DOCUMENTS
def get_unique_documents(ranked_chunks):
    unique_documents = []
    seen_sources = set()
    for chunk in ranked_chunks:
        source = normalize_path(chunk["source"])
        if source not in seen_sources:
            seen_sources.add(source)
            unique_documents.append(chunk)
    return unique_documents

# 5. RETRIEVE USING FAISS
def retrieve_faiss(question, index, metadata):

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True)
    question_embedding = np.asarray(
        question_embedding,
        dtype="float32")
    candidate_count = min(CANDIDATE_K, index.ntotal)

    scores, indices = index.search(
        question_embedding,
        candidate_count)
    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = metadata[idx]
        candidates.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "content": chunk["content"],
            "title": chunk["document_title"]})
    return get_unique_documents(candidates)

# 6. CROSS-ENCODER RERANKING
def retrieve_reranked(question, candidates):
    if not candidates:
        return []
    pairs = [
        [question, document["content"]]
        for document in candidates]
    scores = reranker_model.predict(pairs)
    reranked = []
    for document, score in zip(candidates, scores):
        updated_document = document.copy()
        updated_document["rerank_score"] = float(score)
        reranked.append(updated_document)
    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True)
    return get_unique_documents(reranked)

# 7. CALCULATE METRICS
def calculate_metrics(ranked_documents, expected_source):
    expected_source = normalize_path(expected_source)
    relevant_rank = None
    for rank, document in enumerate(ranked_documents, start=1):
        actual_source = normalize_path(document["source"])
        if actual_source.endswith(expected_source):
            relevant_rank = rank
            break
    hit_at_1 = int(relevant_rank is not None and relevant_rank <= 1)
    hit_at_3 = int(relevant_rank is not None and relevant_rank <= 3)
    hit_at_5 = int(relevant_rank is not None and relevant_rank <= 5)
    reciprocal_rank = (
        1 / relevant_rank
        if relevant_rank is not None
        else 0)
    return {
        "rank": relevant_rank if relevant_rank else "Not Found",
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "reciprocal_rank": reciprocal_rank}

# 8. EVALUATE ONE EXPERIMENT
def evaluate_experiment(experiment):
    name = experiment["name"]
    chunk_size = experiment["chunk_size"]
    overlap = experiment["overlap"]
    model_folder = EMBEDDING_MODEL.split("/")[-1]
    index_dir = (
        EXPERIMENT_DIR /
        f"index_{model_folder}_{chunk_size}_{overlap}")
    index_file = index_dir / "kubernetes.index"
    metadata_file = index_dir / "metadata.pkl"
    csv_file = RESULTS_DIR / f"{name}_evaluation.csv"
    report_file = RESULTS_DIR / f"{name}_report.txt"
    print("\n" + "=" * 55)
    print(f"RUNNING {name}")
    print("=" * 55)
    if not index_file.exists() or not metadata_file.exists():
        raise FileNotFoundError(
            f"Index or metadata missing for {name}: {index_dir}")
    index = faiss.read_index(str(index_file))
    with open(metadata_file, "rb") as file:
        metadata = pickle.load(file)
    print("Chunk size:", chunk_size)
    print("Overlap:", overlap)
    print("Total chunks:", index.ntotal)
    if index.ntotal != len(metadata):
        raise ValueError("Index and metadata counts do not match.")
    available_sources = {
        normalize_path(chunk["source"])
        for chunk in metadata}
    for item in questions:
        expected_source = normalize_path(item["expected_source"])
        found = any(
            source.endswith(expected_source)
            for source in available_sources)
        if not found:
            raise ValueError(
                f"Expected source missing: {item['expected_source']}")
    print("All expected source documents found.")
    results = []
    for position, item in enumerate(questions, start=1):
        question = item["question"]
        expected_source = item["expected_source"]
        print(
            f"\n{name} - Question {position}/{len(questions)}")
        faiss_documents = retrieve_faiss(
            question,
            index,
            metadata)
        reranked_documents = retrieve_reranked(
            question,
            faiss_documents)
        faiss_metrics = calculate_metrics(
            faiss_documents,
            expected_source)
        reranker_metrics = calculate_metrics(
            reranked_documents,
            expected_source)
        print("FAISS rank:", faiss_metrics["rank"])
        print("Reranked rank:", reranker_metrics["rank"])
        results.append({
            "question_id": item["id"],
            "question": question,
            "expected_source": expected_source,
            "faiss_rank": faiss_metrics["rank"],
            "faiss_hit_at_1": faiss_metrics["hit_at_1"],
            "faiss_hit_at_3": faiss_metrics["hit_at_3"],
            "faiss_hit_at_5": faiss_metrics["hit_at_5"],
            "faiss_mrr": faiss_metrics["reciprocal_rank"],
            "reranker_rank": reranker_metrics["rank"],
            "reranker_hit_at_1": reranker_metrics["hit_at_1"],
            "reranker_hit_at_3": reranker_metrics["hit_at_3"],
            "reranker_hit_at_5": reranker_metrics["hit_at_5"],
            "reranker_mrr": reranker_metrics["reciprocal_rank"]})
    total = len(results)
    def average(column):
        return sum(row[column] for row in results) / total
    summary = {
        "FAISS Hit@1": average("faiss_hit_at_1"),
        "FAISS Hit@3": average("faiss_hit_at_3"),
        "FAISS Hit@5": average("faiss_hit_at_5"),
        "FAISS MRR": average("faiss_mrr"),
        "Cross-Encoder Hit@1": average("reranker_hit_at_1"),
        "Cross-Encoder Hit@3": average("reranker_hit_at_3"),
        "Cross-Encoder Hit@5": average("reranker_hit_at_5"),
        "Cross-Encoder MRR": average("reranker_mrr")}
    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    with open(report_file, "w", encoding="utf-8") as file:
        file.write(f"ASK THE DOCS - {name} EVALUATION\n")
        file.write("=" * 45 + "\n")
        file.write(f"Chunk size: {chunk_size}\n")
        file.write(f"Overlap: {overlap}\n")
        file.write(f"Embedding model: {EMBEDDING_MODEL}\n")
        file.write(f"Total questions: {total}\n\n")
        for metric, value in summary.items():
            file.write(f"{metric}: {value:.4f}\n")
        file.write(
            "\nMetrics measure expected source-document retrieval, "
            "not answer correctness.\n")
    print(f"\n{name} completed!")
    for metric, value in summary.items():
        print(f"{metric}: {value:.2%}" if "Hit@" in metric
              else f"{metric}: {value:.4f}")
    print("CSV saved:", csv_file)
    print("Report saved:", report_file)
    return summary

# 9. RUN BOTH EXPERIMENTS
all_summaries = {}
for experiment in EXPERIMENTS:
    all_summaries[experiment["name"]] = evaluate_experiment(
        experiment)

# 10. SAVE COMPARISON REPORT
comparison_file = RESULTS_DIR / "chunking_comparison_report.txt"
with open(comparison_file, "w", encoding="utf-8") as file:
    file.write("ASK THE DOCS - CHUNKING COMPARISON\n")
    file.write("=" * 55 + "\n\n")
    file.write(f"Embedding model: {EMBEDDING_MODEL}\n")
    file.write(f"Evaluation questions: {len(questions)}\n\n")
    for experiment in EXPERIMENTS:
        name = experiment["name"]
        summary = all_summaries[name]
        file.write(f"\n{name}\n")
        file.write("-" * 30 + "\n")
        file.write(f"Chunk size: {experiment['chunk_size']}\n")
        file.write(f"Overlap: {experiment['overlap']}\n")
        for metric, value in summary.items():
            file.write(f"{metric}: {value:.4f}\n")
    file.write(
        "\nNote: These results evaluate expected source-document "
        "retrieval, not answer correctness.\n")

# 11. DISPLAY FINAL COMPARISON
print("\n========== EXPERIMENT COMPARISON ==========")
for name, summary in all_summaries.items():
    print(f"\n{name}")
    for metric, value in summary.items():
        print(f"{metric}: {value:.2%}" if "Hit@" in metric
              else f"{metric}: {value:.4f}")
print("\nComparison report saved:")
print(comparison_file)
print("\nALL EXPERIMENTS COMPLETED SUCCESSFULLY!")