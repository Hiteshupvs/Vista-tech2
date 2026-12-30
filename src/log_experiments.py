import mlflow # type: ignore
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results" / "experiments"
mlflow.set_tracking_uri(
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}")
mlflow.set_experiment("AskTheDocs_Chunking_Experiments")
experiments = [{
        "name": "E1",
        "chunk_size": 1000,
        "overlap": 200,
        "total_chunks": 5210,
        "faiss_hit1": 0.70,
        "faiss_hit3": 0.90,
        "faiss_hit5": 0.9333,
        "faiss_mrr": 0.7942,
        "reranker_hit1": 0.7333,
        "reranker_hit3": 0.90,
        "reranker_hit5": 0.90,
        "reranker_mrr": 0.8169
    },
    {
        "name": "E2",
        "chunk_size": 500,
        "overlap": 100,
        "total_chunks": 10307,
        "faiss_hit1": 0.70,
        "faiss_hit3": 0.8667,
        "faiss_hit5": 0.8667,
        "faiss_mrr": 0.7830,
        "reranker_hit1": 0.60,
        "reranker_hit3": 0.8333,
        "reranker_hit5": 0.90,
        "reranker_mrr": 0.7153}]
for exp in experiments:
    with mlflow.start_run(run_name=exp["name"]):
        mlflow.log_param("chunk_size", exp["chunk_size"])
        mlflow.log_param("chunk_overlap", exp["overlap"])
        mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")
        mlflow.log_param("reranker_model", "ms-marco-MiniLM-L-6-v2")
        mlflow.log_param("total_chunks", exp["total_chunks"])
        mlflow.log_param("evaluation_questions", 30)
        mlflow.log_metric("faiss_hit_at_1", exp["faiss_hit1"])
        mlflow.log_metric("faiss_hit_at_3", exp["faiss_hit3"])
        mlflow.log_metric("faiss_hit_at_5", exp["faiss_hit5"])
        mlflow.log_metric("faiss_mrr", exp["faiss_mrr"])
        mlflow.log_metric("reranker_hit_at_1", exp["reranker_hit1"])
        mlflow.log_metric("reranker_hit_at_3", exp["reranker_hit3"])
        mlflow.log_metric("reranker_hit_at_5", exp["reranker_hit5"])
        mlflow.log_metric("reranker_mrr", exp["reranker_mrr"])
        report_file = RESULTS_DIR / f"{exp['name']}_report.txt"
        if report_file.exists():
            mlflow.log_artifact(str(report_file))
        print(f"{exp['name']} logged successfully!")
print("\nAll experiments logged to MLflow!")