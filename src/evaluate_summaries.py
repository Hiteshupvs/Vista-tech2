import csv
from pathlib import Path
from summarizer import load_documents, summarize_document

# 1. PROJECT CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "summary_evaluation.csv"

# 2. LOAD DOCUMENTS
print("Loading Kubernetes documents...")
documents = load_documents()

# 3. SELECT 10 DOCUMENTS ACROSS DIFFERENT LENGTHS
documents = sorted(documents, key=lambda x: len(x["content"]))
selected_documents = []
for i in range(10):
    index = round(i * (len(documents) - 1) / 9)
    selected_documents.append(documents[index])
print("Selected 10 documents for evaluation.")

# 4. GENERATE AND EVALUATE SUMMARIES
results = []
for i, doc in enumerate(selected_documents, start=1):
    print(f"\nGenerating summary {i}/10: {doc['title']}")
    try:
        summary = summarize_document(doc["content"])
        status = "Generated"
    except Exception as error:
        summary = ""
        status = f"Failed: {error}"
    results.append({
        "document_title": doc["title"],
        "source": doc["source"],
        "content_length": len(doc["content"]),
        "summary": summary,
        "generation_status": status,
        "factual_accuracy": "",
        "information_coverage": "",
        "bullet_format": "",
        "overall_result": "",
        "comments": ""})

# 5. SAVE RESULTS
fieldnames = list(results[0].keys())
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)
print("\n========== SUMMARY EVALUATION ==========")
print("Total documents:", len(results))
print("Successfully generated:", sum(1 for x in results if x["generation_status"] == "Generated"))
print("Failed:", sum(1 for x in results if x["generation_status"] != "Generated"))
print("Results saved to:", OUTPUT_FILE)