import csv
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "results" / "summary_evaluation.csv"
evaluations = {
    "Certificates": ("Correct", "Good", "Pass", "Partly", "Accurate but highly repetitive."),
    "Configure Pod Initialization": ("Partly", "Good", "Pass", "Partly", "Mostly accurate, but contains unsupported examples and repetition."),
    "Managing Secret Using Kustomize": ("Correct", "Good", "Pass", "Correct", "Accurately summarizes Secret generation, data sources, hash-based naming and updates."),
    "Kubectl": ("Correct", "Good", "Pass", "Correct", "Accurately covers kubectl configuration, operations, plugins and version compatibility, with minor repetition."),
    "Leases": ("Partly", "Adequate", "Pass", "Partly", "Mostly accurate, but the name-collision and garbage-collection statements are too broadly presented."),
    "Nodelocaldns": ("Partly", "Good", "Pass", "Partly", "Covers the main caching and memory concepts, but omits configuration details and mischaracterizes max_concurrent."),
    "Dynamic Containers": ("Partly", "Good", "Pass", "Partly", "Covers the main feature, but omits several important limitations."),
    "Kubectl Plugins": ("Correct", "Adequate", "Pass", "Correct", "Accurately covers installation, naming and distribution, but omits plugin conflicts and command precedence."),
    "Custom Resources": ("Correct", "Good", "Pass", "Correct", "Accurately covers custom resources, controllers, declarative APIs and access methods."),
    "Custom Resource Definitions": ("Partly", "Adequate", "Pass", "Partly", "Main steps are correct, but the schema field is incorrectly described as a top-level CRD field.")
}
with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames
    rows = list(reader)
if not fieldnames:
    raise ValueError("CSV file has no headers.")
required = ["factual_accuracy", "information_coverage", "bullet_format", "overall_result", "comments"]
for column in required:
    if column not in fieldnames:
        raise ValueError(f"Missing CSV column: {column}")
updated = 0
for row in rows:
    title = row["document_title"]
    if title in evaluations:
        row["factual_accuracy"], row["information_coverage"], row["bullet_format"], row["overall_result"], row["comments"] = evaluations[title]
        updated += 1
if updated != 10:
    raise ValueError(f"Expected to update 10 summaries, but updated {updated}.")
with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print("Summary evaluation completed successfully!")
print(f"Evaluated summaries: {updated}/10")
print(f"Updated file: {CSV_FILE}")