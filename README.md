# AskTheDocs: An IT Helpdesk Assistant Using Retrieval-Augmented Generation

## 1. Project Overview

AskTheDocs is a Retrieval-Augmented Generation (RAG) based chatbot designed to answer Kubernetes-related technical questions using official Kubernetes documentation.

The system retrieves relevant documentation passages, reranks them using a Cross-Encoder, and generates grounded answers using a locally running Large Language Model (LLM) through Ollama.

It also provides document summarization, retrieval evaluation, prompt comparison, and low-confidence query handling.

## 2. Objectives

- Collect and preprocess official Kubernetes documentation.
- Divide documents into manageable text chunks.
- Generate semantic embeddings and store them in a FAISS index.
- Retrieve relevant documentation for user questions.
- Improve retrieval using Cross-Encoder reranking.
- Generate answers using a locally hosted LLM.
- Provide source-grounded answers with citations.
- Evaluate retrieval performance and compare prompt strategies.
- Implement document summarization and low-confidence guardrails.
- Track chunking experiments using MLflow.

## 3. Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector database | FAISS |
| Reranking model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Language model | Ollama - llama3.2:3b |
| User interface | Streamlit |
| Experiment tracking | MLflow |
| Data processing | JSON, CSV, NumPy |
| API communication | Requests |

## 4. Dataset Collection and Preprocessing

The dataset was collected from the official Kubernetes documentation repository:

https://github.com/kubernetes/website

Documentation was collected from:
- Concepts
- Tasks

The processed dataset contains:

- Total documents: 404
- Concepts documents: 192
- Tasks documents: 212
- Total content: approximately 4 million characters
- Missing document fields: 0
- Duplicate documents: 0

The preprocessing stage removes unnecessary Markdown formatting and cleans the document content while preserving useful technical information.

Processed documents are stored in:

`data/processed/documents.json`

## 5. Document Chunking

Documents are divided into overlapping text chunks to support semantic retrieval.

Two chunking configurations were compared.

| Experiment | Chunk Size | Overlap | Number of Chunks |
|---|---:|---:|---:|
| E1 | 1000 | 200 | 5210 |
| E2 | 500 | 100 | 10307 |

The embedding model remained the same for both experiments.

### Chunking experiment results

| Metric | E1 | E2 |
|---|---:|---:|
| FAISS Hit@1 | 70.00% | 70.00% |
| FAISS Hit@3 | 90.00% | 86.67% |
| FAISS Hit@5 | 93.33% | 86.67% |
| FAISS MRR | 0.7942 | 0.7830 |
| Cross-Encoder Hit@1 | 73.33% | 60.00% |
| Cross-Encoder Hit@3 | 90.00% | 83.33% |
| Cross-Encoder Hit@5 | 90.00% | 90.00% |
| Cross-Encoder MRR | 0.8169 | 0.7153 |

**Selected configuration:** E1 (1000-character chunks with 200-character overlap).

E1 performed better on most evaluation metrics and produced fewer chunks.

Note: Both experiments used the same embedding model. A complete 2 × 2 comparison involving two chunk sizes and two embedding models was not performed.

## 6. RAG Architecture

The system follows these stages:

1. User submits a Kubernetes question.
2. The embedding model converts the question into a vector.
3. FAISS retrieves the top 10 candidate chunks.
4. The Cross-Encoder reranks the retrieved candidates.
5. The top 4 relevant passages are selected.
6. The detailed grounding prompt combines the question and retrieved context.
7. Ollama generates the answer using Llama 3.2.
8. The answer is displayed with source references.

### Retrieval configuration

- Embedding model: all-MiniLM-L6-v2
- Vector index: FAISS IndexFlatIP
- Candidate retrieval: 10
- Final retrieved passages: 4
- Reranker: ms-marco-MiniLM-L-6-v2
- Similarity threshold: 0.35

## 7. Retrieval Evaluation

A test dataset containing 30 Kubernetes questions and their expected source documents was created.

### Results

| Metric | FAISS | Cross-Encoder |
|---|---:|---:|
| Hit@1 | 56.67% | 73.33% |
| Hit@3 | 86.67% | 86.67% |
| Hit@5 | 90.00% | 96.67% |
| MRR | 0.7235 | 0.8075 |

The Cross-Encoder improved Hit@1, Hit@5, and MRR.

These metrics measure retrieval of expected source documents, not the factual correctness of generated answers.

## 8. Prompt Comparison

Two prompt strategies were evaluated using 10 questions selected from the 30-question evaluation dataset.

- Prompt A: Existing detailed grounding prompt.
- Prompt B: Basic grounded prompt.

Both prompts received the same retrieved documentation.

| Evaluation | Prompt A | Prompt B |
|---|---:|---:|
| Correct | 8 | 2 |
| Partly | 2 | 8 |
| Wrong | 0 | 0 |
| Refused | 0 | 0 |

Prompt A achieved 80% fully correct answers, while Prompt B achieved 20%.

The detailed prompt was selected for the final chatbot.

Evaluation was performed using an automated LLM judge and has not been independently human-verified.

## 9. Document Summarization

A summarization mode was implemented using Ollama and Llama 3.2.

The summarization pipeline:
1. Loads the selected Kubernetes document.
2. Divides long documents into smaller sections.
3. Generates partial summaries.
4. Combines the partial summaries.
5. Produces a final five-bullet summary.

Ten documents were selected for summary evaluation.

The evaluation considered:
- Factual accuracy
- Information coverage
- Five-bullet formatting
- Overall result

All 10 summary generations completed successfully.

The evaluation results are available in `results/summary_evaluation.csv`.

## 10. Guardrails

A low-confidence retrieval guardrail was implemented.

When the maximum FAISS similarity score is below 0.35, the chatbot rejects the query instead of generating an unsupported answer.

Rejected queries are recorded in:

`results/low_confidence_queries.csv`

The chatbot responds that it cannot answer based on the available Kubernetes documentation when retrieved information is insufficient.

## 11. MLflow Experiment Tracking

MLflow was used to record the E1 and E2 chunking experiments.

The tracked information includes:
- Chunk size
- Chunk overlap
- Number of chunks
- Retrieval metrics
- Cross-Encoder evaluation metrics

Experiment tracking is stored using SQLite in `mlflow.db`.

## 12. Project Structure

```text
AskTheDocs/
│
├── data/
│   ├── raw/
│   │   └── kubernetes/
│   └── processed/
│       ├── documents.json
│       ├── chunks.json
│       ├── faiss_index/
│       └── experiments/
│
├── src/
│   ├── app.py
│   ├── collect_docs.py
│   ├── chunk_docs.py
│   ├── build_index.py
│   ├── retrieve.py
│   ├── rag_chat.py
│   ├── summarizer.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_summaries.py
│   ├── compare_prompts.py
│   └── log_experiments.py
│
├── tests/
│   └── test_questions.json
│
├── results/
│   ├── experiments/
│   ├── retrieval_evaluation.csv
│   ├── retrieval_evaluation_report.txt
│   ├── prompt_comparison.csv
│   ├── prompt_comparison_report.txt
│   ├── summary_evaluation.csv
│   └── low_confidence_queries.csv
│
├── mlruns/
├── mlflow.db
├── requirements.txt
└── README.md
```

## 13. Installation and Execution

### Prerequisites

- Python 3.10 or later
- Ollama
- Git
- Sufficient memory and disk space for local language and embedding models

### Step 1: Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 2: Install and download the Ollama model

Install Ollama from:

https://ollama.com/

Then run:

```powershell
ollama pull llama3.2:3b
```

Ensure Ollama is running locally.

### Step 3: Build the FAISS index

```powershell
python src/build_index.py
```

### Step 4: Run the command-line chatbot

```powershell
python src/rag_chat.py
```

### Step 5: Run the Streamlit application

```powershell
streamlit run src/app.py
```

Open the local address displayed by Streamlit, normally:

`http://localhost:8501`

### Step 6: Run retrieval evaluation

```powershell
python src/evaluate_retrieval.py
```

### Step 7: Run summary evaluation

```powershell
python src/evaluate_summaries.py
```

### Step 8: Run prompt comparison

```powershell
python src/compare_prompts.py
```

### Step 9: View MLflow experiments

```powershell
mlflow ui
```

Open:

`http://127.0.0.1:5000`

## 14. Limitations

- The chatbot is limited to the collected Kubernetes documentation.
- Answer quality depends on retrieval relevance and the language model.
- Local model inference can take time and may occasionally time out.
- Automated LLM evaluation may not identify every factual error.
- Prompt comparison used a 10-question subset.
- Chunking experiments compared two configurations using one embedding model rather than a complete 2 × 2 experiment.
- The system is intended as a documentation assistance tool, not a replacement for official Kubernetes documentation or expert review.

## 15. Future Improvements

- Compare additional embedding models.
- Perform a complete chunk-size and embedding-model experiment.
- Improve citation consistency.
- Add more evaluation questions.
- Introduce human evaluation alongside automated judging.
- Improve summary formatting and factual coverage.
- Explore hybrid retrieval techniques.

## 16. Documentation Attribution and License

This project uses content from the official Kubernetes documentation repository:

https://github.com/kubernetes/website

Kubernetes documentation is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

License information:

https://creativecommons.org/licenses/by/4.0/

Kubernetes documentation is used for educational and project purposes with attribution to the Kubernetes community.

---

**Project:** AskTheDocs – An IT Helpdesk Assistant Using Retrieval-Augmented Generation

**Primary purpose:** Answer Kubernetes documentation questions using retrieval-augmented generation.

**Final system:** FAISS + Sentence Transformers + Cross-Encoder + Ollama + Llama 3.2 + Streamlit.