import re
import json
from pathlib import Path

# 1. PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIRS = [
    BASE_DIR / "data/raw/kubernetes/content/en/docs/concepts",
    BASE_DIR / "data/raw/kubernetes/content/en/docs/tasks"]
OUTPUT_DIR = BASE_DIR / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. PRESERVE READABLE TEXT IN HUGO SHORTCODES
def preserve_shortcode_text(match):
    shortcode = match.group(0)
    text_match = re.search(
        r'\btext\s*=\s*(["\'])(.*?)\1',
        shortcode,
        flags=re.DOTALL)
    if text_match:
        return text_match.group(2)
    return ""

# 3. CLEAN MARKDOWN
def clean_markdown(text):
    text = re.sub(
        r"\A---\s*\n.*?\n---\s*(?:\n|$)",
        "",
        text,
        flags=re.DOTALL)
    text = re.sub(
        r"\{\{<.*?>\}\}",
        preserve_shortcode_text,
        text,
        flags=re.DOTALL)
    text = re.sub(
        r"\{\{%.*?%\}\}",
        preserve_shortcode_text,
        text,
        flags=re.DOTALL)
    text = re.sub(
        r"<!--.*?-->",
        "",
        text,
        flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# 4. COLLECT DOCUMENTS
documents = []
for folder in SOURCE_DIRS:
    for file in folder.rglob("*.md"):
        try:
            content = file.read_text(encoding="utf-8")
            content = clean_markdown(content)
            if len(content) < 100:
                continue
            title = file.stem.replace("-", " ").title()
            documents.append({
                "title": title,
                "content": content,
                "source": str(file.relative_to(BASE_DIR))})
        except Exception as e:
            print(f"Error reading {file}: {e}")

# 5. SAVE PROCESSED DOCUMENTS
output_file = OUTPUT_DIR / "documents.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(
        documents,
        f,
        indent=4,
        ensure_ascii=False)

# 6. DOCUMENT COLLECTION REPORT
print("\n========== DOCUMENT COLLECTION REPORT ==========")
print("Total valid documents:", len(documents))
print("Concepts:", sum(1 for doc in documents if "concepts" in Path(doc["source"]).parts))
print("Tasks:", sum(1 for doc in documents if "tasks" in Path(doc["source"]).parts))
print("Saved to:", output_file)
print("================================================")