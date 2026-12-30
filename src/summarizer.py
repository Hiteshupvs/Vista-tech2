import json
from pathlib import Path
import requests

# 1. PROJECT CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_FILE = (
    BASE_DIR / "data" / "processed" / "documents.json")
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"
MAX_CHUNK_LENGTH = 6000

# 2. LOAD DOCUMENTS
def load_documents():
    with open(
        DOCUMENTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        documents = json.load(file)
    return documents

# 3. SPLIT LONG DOCUMENTS
def split_document(content):
    paragraphs = content.split("\n")
    chunks = []
    current_chunk = ""
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > MAX_CHUNK_LENGTH:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""
            for start in range(
                0,
                len(paragraph),
                MAX_CHUNK_LENGTH):
                chunks.append(
                    paragraph[
                        start:start + MAX_CHUNK_LENGTH])
            continue
        if len(current_chunk) + len(paragraph) > MAX_CHUNK_LENGTH:
            chunks.append(current_chunk)
            current_chunk = paragraph
        else:
            if current_chunk:
                current_chunk += "\n"
            current_chunk += paragraph
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

# 4. GENERATE A SUMMARY USING OLLAMA
def generate_summary(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 400
            }
        },
        timeout=600
    )
    response.raise_for_status()
    result = response.json()
    answer = result.get(
        "message", {}
    ).get("content", "").strip()
    if not answer:
        raise ValueError(
            "Ollama returned an empty summary.")
    return answer

# 5. SUMMARIZE THE COMPLETE DOCUMENT
def summarize_document(content):
    chunks = split_document(content)
    if not chunks:
        return "The document does not contain enough content to summarize."
    partial_summaries = []
    for i, chunk in enumerate(chunks, start=1):
        prompt = f"""
You are AskTheDocs, a Kubernetes documentation
summarization assistant.
Summarize the following documentation section.
RULES:
1. Use ONLY the information in the section.
2. Preserve important technical details.
3. Do not invent commands, configuration fields,
   or Kubernetes features.
4. Write no more than 3 concise bullet points.
5. Do not add information from general knowledge.
DOCUMENTATION SECTION {i}:
{chunk}
SECTION SUMMARY:
"""
        summary = generate_summary(prompt)
        partial_summaries.append(summary)
    combined_summary = "\n".join(partial_summaries)
    final_prompt = f"""
You are AskTheDocs, a Kubernetes documentation
summarization assistant.
Create a final summary of the original document.
RULES:
1. Produce EXACTLY 5 bullet points.
2. Use ONLY the information in the supplied
   section summaries.
3. Preserve the most important technical information.
4. Avoid repetition.
5. Do not invent commands or technical details.
6. Keep every bullet concise and understandable.
7. Do not add an introduction or conclusion.
SECTION SUMMARIES:
{combined_summary}
FINAL SUMMARY:
"""
    return generate_summary(final_prompt)