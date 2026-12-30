import csv
import json
import re
from pathlib import Path
from collections import Counter
import requests
from rag_chat import retrieve_documents, generate_answer, LOW_RETRIEVAL_THRESHOLD
BASE_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = BASE_DIR / "tests" / "test_questions.json"
RESULTS_DIR = BASE_DIR / "results"
CSV_FILE = RESULTS_DIR / "prompt_comparison.csv"
REPORT_FILE = RESULTS_DIR / "prompt_comparison_report.txt"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"
def generate_prompt_b(question, documents):
    context = "\n".join(
        f"[Source {i}]\nDocument: {doc['title']}\nContent:\n{doc['content']}"
        for i, doc in enumerate(documents, start=1))
    prompt = f"""You are AskTheDocs, a Kubernetes documentation assistant.
Answer the question using only the retrieved documentation.
Rules:
1. Do not invent facts, commands, or configuration details.
2. If the documentation does not contain the answer, say so.
3. Keep the answer clear and beginner-friendly.
4. Cite factual statements using [Source 1], [Source 2], etc.
5. Include examples only when supported by the documentation.
Retrieved documentation:
{context}
Question: {question}
Answer:"""
    return call_ollama(prompt)
def call_ollama(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "num_predict": 400}
        },
        timeout=600)
    response.raise_for_status()
    answer = response.json().get("message", {}).get("content", "").strip()
    if not answer:
        raise ValueError("Ollama returned an empty response.")
    return answer
def judge_answers(question, documents, answer_a, answer_b):
    context = "\n".join(
        f"[Source {i}]\nDocument: {doc['title']}\nContent:\n{doc['content']}"
        for i, doc in enumerate(documents, start=1))
    prompt = f"""You are an impartial evaluator of a Kubernetes documentation chatbot.
Evaluate both answers using ONLY the retrieved documentation.
Question: {question}
Retrieved documentation:
{context}
Prompt A answer:
{answer_a}
Prompt B answer:
{answer_b}
For each answer, assign exactly one rating:
Correct = factually supported and answers the question.
Partly = mostly correct but has omissions or some unsupported details.
Wrong = contains a major factual error or substantially unsupported claims.
Refused = does not answer and says it cannot answer.
Return only valid JSON in this format:
{{"prompt_a":"Correct","prompt_b":"Partly"}}
Do not include explanations or Markdown."""
    result = call_ollama(prompt)
    match = re.search(r"\{.*\}", result, re.DOTALL)
    if not match:
        raise ValueError("Could not parse evaluator response.")
    ratings = json.loads(match.group(0))
    allowed = {"Correct", "Partly", "Wrong", "Refused"}
    rating_a = ratings.get("prompt_a", "Review Needed")
    rating_b = ratings.get("prompt_b", "Review Needed")
    if rating_a not in allowed:
        rating_a = "Review Needed"
    if rating_b not in allowed:
        rating_b = "Review Needed"
    return rating_a, rating_b
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)
    if len(questions) > 10:
        selected_indices = [
            round(i * (len(questions) - 1) / 9)
            for i in range(10)]
        questions = [questions[i] for i in selected_indices]
    print("PROMPT COMPARISON")
    print("Questions selected:", len(questions))
    print("Prompt A: Existing detailed prompt")
    print("Prompt B: Basic grounded prompt")
    fields = [
        "question_id", "question", "expected_source",
        "retrieved_documents", "prompt_a_answer",
        "prompt_a_rating", "prompt_b_answer",
        "prompt_b_rating"]
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for number, item in enumerate(questions, start=1):
            question = item["question"]
            print(f"\nEvaluating question {number}/{len(questions)}: {question}")
            try:
                documents = retrieve_documents(question)
                if not documents:
                    answer_a = "I don't know based on the available documentation."
                    answer_b = answer_a
                    rating_a = "Refused"
                    rating_b = "Refused"
                elif documents[0]["max_faiss_score"] < LOW_RETRIEVAL_THRESHOLD:
                    answer_a = "I don't know based on the available documentation."
                    answer_b = answer_a
                    rating_a = "Refused"
                    rating_b = "Refused"
                else:
                    answer_a = generate_answer(question, documents)
                    answer_b = generate_prompt_b(question, documents)
                    rating_a, rating_b = judge_answers(
                        question, documents, answer_a, answer_b)
                row = {
                    "question_id": item["id"],
                    "question": question,
                    "expected_source": item["expected_source"],
                    "retrieved_documents": "; ".join(
                        doc["title"] for doc in documents),
                    "prompt_a_answer": answer_a,
                    "prompt_a_rating": rating_a,
                    "prompt_b_answer": answer_b,
                    "prompt_b_rating": rating_b}
            except Exception as error:
                print("Evaluation error:", error)
                row = {
                    "question_id": item["id"],
                    "question": question,
                    "expected_source": item["expected_source"],
                    "retrieved_documents": "",
                    "prompt_a_answer": "",
                    "prompt_a_rating": "Review Needed",
                    "prompt_b_answer": "",
                    "prompt_b_rating": "Review Needed"}
            writer.writerow(row)
            file.flush()
            print("Prompt A:", row["prompt_a_rating"])
            print("Prompt B:", row["prompt_b_rating"])
    with open(CSV_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    ratings_a = Counter(row["prompt_a_rating"] for row in rows)
    ratings_b = Counter(row["prompt_b_rating"] for row in rows)
    total = len(rows)
    wrong_a = ratings_a["Wrong"]
    wrong_b = ratings_b["Wrong"]
    report = [
        "ASK THE DOCS - PROMPT COMPARISON REPORT",
        "=" * 45,
        f"Questions evaluated: {total}",
        "Prompt A: Existing detailed prompt",
        "Prompt B: Basic grounded prompt",
        "",
        "PROMPT A RESULTS"]
    for rating in ["Correct", "Partly", "Wrong", "Refused", "Review Needed"]:
        report.append(f"{rating}: {ratings_a[rating]}")
    report.extend(["", "PROMPT B RESULTS"])
    for rating in ["Correct", "Partly", "Wrong", "Refused", "Review Needed"]:
        report.append(f"{rating}: {ratings_b[rating]}")
    report.extend([
        "",
        "WRONG ANSWER COMPARISON",
        f"Prompt A wrong answers: {wrong_a}/{total}",
        f"Prompt B wrong answers: {wrong_b}/{total}",
        f"Change in wrong answers (B - A): {wrong_b - wrong_a}",
        f"Prompt A wrong-answer rate: {wrong_a / total * 100:.2f}%",
        f"Prompt B wrong-answer rate: {wrong_b / total * 100:.2f}%",
        "",
        "Evaluation method: Automated LLM judging against the same retrieved documentation.",
        "Note: Results are automated estimates and have not been independently human-verified."
    ])
    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")
    print("\n" + "\n".join(report))
    print("\nCSV saved to:", CSV_FILE)
    print("Report saved to:", REPORT_FILE)
if __name__ == "__main__":
    main()