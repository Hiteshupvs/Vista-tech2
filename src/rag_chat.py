import pickle
import csv
from pathlib import Path
from datetime import datetime
import faiss  # type: ignore
import numpy as np
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder  # type: ignore

# 1. PROJECT CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "data" / "processed" / "faiss_index"
INDEX_FILE = INDEX_DIR / "kubernetes.index"
METADATA_FILE = INDEX_DIR / "metadata.pkl"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULTS_DIR / "low_confidence_queries.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"
CANDIDATE_K = 10
TOP_K = 4
LOW_RETRIEVAL_THRESHOLD = 0.35

# 2. LOAD MODELS AND FAISS INDEX
print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print("Loading Cross-Encoder reranker...")
reranker_model = CrossEncoder(RERANKER_MODEL)
print("Loading FAISS index...")
index = faiss.read_index(str(INDEX_FILE))
with open(METADATA_FILE, "rb") as file:
    metadata = pickle.load(file)
print("\nRAG components loaded successfully!")
print("Total indexed chunks:", index.ntotal)

# 3. RETRIEVE RELEVANT DOCUMENTS
def retrieve_documents(question, top_k=TOP_K):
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
            "title": chunk["document_title"],
            "source": chunk["source"],
            "content": chunk["content"] })
    if not candidates:
        return []
    max_faiss_score = max(
        doc["score"] for doc in candidates)
    for doc in candidates:
        doc["max_faiss_score"] = max_faiss_score
    pairs = [
        [question, doc["content"]]
        for doc in candidates]
    rerank_scores = reranker_model.predict(pairs)
    for doc, rerank_score in zip(candidates, rerank_scores):
        doc["rerank_score"] = float(rerank_score)
    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True)
    return candidates[:top_k]

# 4. LOG LOW-CONFIDENCE QUESTIONS
def log_low_confidence(question, score):
    file_exists = LOG_FILE.exists()
    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow([
                "timestamp",
                "question",
                "max_faiss_score",
                "threshold",
                "status"
            ])
        writer.writerow([
            datetime.now().astimezone().isoformat(),
            question,
            score,
            LOW_RETRIEVAL_THRESHOLD,
            "Rejected"])
    print("Low-confidence query logged successfully.")

#5. GENERATE ANSWER USING LLM   
def generate_answer(question, documents):
    """
    Generate a grounded answer using retrieved Kubernetes documentation.
    """
    context_parts = []
    for i, doc in enumerate(documents, start=1):
        context_parts.append(
            f"""
[Source {i}]
Document: {doc['title']}
File: {doc['source']}
Content:
{doc['content']}
""")
    context = "\n".join(context_parts)
    prompt = f"""
You are AskTheDocs, a Kubernetes documentation assistant.
Your task is to answer the user's question using ONLY
the retrieved Kubernetes documentation provided below.
================ GROUNDING RULES ================
1. Answer only using information directly supported
   by the retrieved Kubernetes documentation.
2. Never invent Kubernetes configuration fields,
   commands, YAML properties, examples, or implementation details.
3. Do not add technical details from general knowledge
   unless they are explicitly supported by the retrieved context.
4. If a retrieved passage is incomplete, corrupted,
   or missing information, do not guess the missing words.
5. Ignore incomplete sentences and use only the
   information that can be understood clearly.
6. Distinguish built-in Kubernetes features from
   external tools and integrations.
7. Include only information relevant to the user's question.
8. If the retrieved documentation does not contain
   enough information, clearly state that the
   documentation does not provide sufficient details.
================ CITATION RULES ================
1. Cite factual statements using [Source 1], [Source 2],
   etc., based on the provided context.
2. Place citations at the END of the sentence they support.
3. Never put citations alone on separate lines.
4. Every factual paragraph or numbered point must
   include an appropriate citation.
5. Use only source numbers provided in the context.
6. Cite only sources that directly support the claim.
7. Never create a separate bibliography inside the answer.
8. Never repeat a statement just to introduce another citation.
9. Do not place citations in headings.
================ ANSWER STRUCTURE ================
1. Start with one short and clear definition when
   the question asks what something is.
2. Explain how the Kubernetes feature works.
3. Use numbered points for multiple steps or practices.
4. Include examples only when directly supported
   by the retrieved documentation.
5. Avoid repeating definitions and conclusions.
6. Keep answers beginner-friendly, clear, and concise.
7. Do not introduce unrelated Kubernetes concepts.
8. Ensure every sentence is complete and understandable.
================ SPECIAL TECHNICAL RULES ================
For ConfigMap questions:
- Explain the documented ways of consuming ConfigMaps.
- Do not claim that command or args directly support
  configMapRef.
- Do not invent YAML fields.
- Explain specific configuration fields only when
  supported by the retrieved documentation.
For Kubernetes Secrets questions:
- Prioritize documented Secret security practices.
- Explain external integrations separately from
  built-in Kubernetes functionality.
- Do not introduce unrelated security topics unless
  directly relevant.
- Never reproduce incomplete source sentences.
- Explain that Base64 encoding is not encryption
  when the retrieved documentation supports this claim.
For Deployment questions:
- Explain the relationship between Deployments,
  ReplicaSets, and Pods accurately.
- Do not invent implementation details.
- Explain replica management only as supported
  by the retrieved documentation.
================ RETRIEVED DOCUMENTATION ================
{context}
================ USER QUESTION ================
{question}
================ YOUR ANSWER ================
Provide a direct, accurate, beginner-friendly answer.
Follow every grounding and citation rule.
Do not include a separate source-reference section.
"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt}],
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 400}},
            timeout=600)
        response.raise_for_status()
        result = response.json()
        answer = result.get("message", {}).get("content", "").strip()
        if not answer:
            return "I could not generate an answer from the available documentation."
        return answer
    except requests.exceptions.Timeout:
        return "The answer generation timed out. Please try again."
    except requests.exceptions.ConnectionError:
        return "Could not connect to Ollama. Please check whether Ollama is running."
    except requests.exceptions.RequestException as e:
        return f"Error generating answer: {e}"
    except (KeyError, ValueError) as e:
        return f"Error processing the generated answer: {e}"

# 6. COMPLETE RAG PIPELINE
def ask_question(question):
    print("\nSearching Kubernetes documentation...")
    documents = retrieve_documents(question)
    if not documents:
        print("\nNo relevant documents retrieved.")
        print("\nI don't know based on the available documentation.")
        log_low_confidence(question, 0.0)
        return
    max_score = documents[0]["max_faiss_score"]
    print("\nMaximum FAISS similarity:",round(max_score, 4))
    if max_score < LOW_RETRIEVAL_THRESHOLD:
        print("\n========== GUARDRAIL ACTIVATED ==========")
        print("I don't know based on the available documentation.")
        print("Retrieved documents are not sufficiently relevant.")
        log_low_confidence(question, max_score)
        print("=========================================")
        return
    print("\n===== RETRIEVED DOCUMENTS =====")
    for i, doc in enumerate(documents, start=1):
        print(f"\nSource {i}")
        print("FAISS similarity:", round(doc["score"], 4))
        print(
            "Reranker score:",
            round(doc["rerank_score"], 4))
        print("Document:", doc["title"])
        print("Chunk ID:", doc["chunk_id"])
        print("File:", doc["source"])
        print("\nContent preview:")
        print(doc["content"][:1000])
    print("\nGenerating answer using Ollama...")
    answer = generate_answer(question, documents)
    print("\n========== ASK THE DOCS ==========")
    print("\nQuestion:", question)
    print("\nAnswer:\n")
    print(answer)
    print("\n========== SOURCE REFERENCES ==========")
    for i, doc in enumerate(documents, start=1):
        print(f"\n[Source {i}]")
        print("Document:", doc["title"])
        print("File:", doc["source"])
        print("Chunk ID:", doc["chunk_id"])
    print("\n======================================")

# 7. CHAT INTERFACE
if __name__ == "__main__":
    print("\n===================================")
    print("       ASK THE DOCS CHATBOT")
    print("===================================")
    print("Ask questions about Kubernetes.")
    print("Type 'exit' to close the chatbot.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("\nThank you for using AskTheDocs!")
            break
        if not question:
            print("Please enter a question.")
            continue
        try:
            ask_question(question)
        except Exception as error:
            print("\nAn unexpected error occurred:")
            print(error)