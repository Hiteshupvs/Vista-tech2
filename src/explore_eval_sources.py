import json
import re
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "documents.json"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 30 topics that we want to evaluate
TOPICS = [
    ("Pods", ["pod", "container"]),
    ("Deployments", ["deployment", "replicas"]),
    ("Services", ["service", "clusterip"]),
    ("Namespaces", ["namespace"]),
    ("ConfigMaps", ["configmap", "configuration"]),
    ("Secrets", ["secret", "sensitive"]),
    ("Liveness probes", ["liveness", "probe"]),
    ("Readiness probes", ["readiness", "probe"]),
    ("Storage", ["storage", "volume"]),
    ("Persistent volumes", ["persistent", "volume"]),
    ("Persistent volume claims", ["persistent", "volume", "claim"]),
    ("StatefulSets", ["statefulset"]),
    ("DaemonSets", ["daemonset"]),
    ("Jobs", ["job", "batch"]),
    ("CronJobs", ["cronjob", "schedule"]),
    ("Labels and selectors", ["label", "selector"]),
    ("Nodes", ["node", "worker"]),
    ("Cluster architecture", ["cluster", "architecture"]),
    ("RBAC", ["rbac", "role", "authorization"]),
    ("Service accounts", ["serviceaccount", "account"]),
    ("Network policies", ["network", "policy"]),
    ("Resource limits", ["resource", "limit", "request"]),
    ("Horizontal autoscaling", ["horizontal", "autoscaling"]),
    ("Rolling updates", ["rolling", "update"]),
    ("Troubleshooting", ["troubleshooting", "debug"]),
    ("kubectl commands", ["kubectl", "command"]),
    ("Ingress", ["ingress"]),
    ("DNS", ["dns", "service"]),
    ("Init containers", ["init", "container"]),
    ("Sidecar containers", ["sidecar", "container"])]
def load_documents():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)
def calculate_score(document, terms):
    source = document.get("source", "").replace("\\", "/").lower()
    title = document.get("title", "").lower()
    content = document.get("content", "").lower()
    heading = source + " " + title
    score = 0
    for term in terms:
        term = term.lower()
        if term in heading:
            score += 5
        if term in content:
            score += 1
    return score
def main():
    documents = load_documents()
    print("TOTAL DOCUMENTS:", len(documents))
    print("\n========== EVALUATION SOURCE SEARCH ==========")
    output_lines = []
    for topic, terms in TOPICS:
        matches = []
        for document in documents:
            score = calculate_score(document, terms)
            if score > 0:
                matches.append((score, document))
        matches.sort(key=lambda item: item[0], reverse=True)
        output_lines.append(f"\nTOPIC: {topic}")
        print(f"\nTOPIC: {topic}")
        if not matches:
            output_lines.append("No matching documents found.")
            print("No matching documents found.")
            continue
        for score, document in matches[:3]:
            source = document.get("source", "Unknown")
            title = document.get("title", "Unknown")
            line = f"Score: {score} | Title: {title} | Source: {source}"
            output_lines.append(line)
            print(line)
    output_file = RESULTS_DIR / "evaluation_source_candidates.txt"
    with open(output_file, "w", encoding="utf-8") as file:
        file.write("\n".join(output_lines))
    print("\n==============================================")
    print("Source search completed.")
    print("Saved results to:", output_file)
if __name__ == "__main__":
    main()