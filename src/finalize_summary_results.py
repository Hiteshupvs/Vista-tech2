import csv
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "results" / "summary_evaluation.csv"

recovered = {
    "Dynamic Containers": """• To use Dynamic Containers, enable the DynamicContainers feature gate on the API server and kubelet, and ensure the node supports it, and the Pod is running on a Linux node in the Running phase.
• Dynamic Containers allow adding and removing app containers from a running Pod without recreating the Pod, enabling faster work execution and framework task management.
• When adding or removing containers through pods/dynamic, consider limitations such as not being able to add or remove init containers, privileged containers, or containers using swap.
• The kubelet allocates and deallocates containers, image changes, and resource changes together, and the API server runs built-in admission controllers to enforce Pod Security admission, LimitRanger, ResourceQuota, and ServiceAccount rules.
• Dynamic containers differ from ephemeral containers, which are for troubleshooting, and require different permissions for each.""",
    "Kubectl Plugins": """• To install a kubectl plugin, move its executable file to anywhere on your PATH, or use Krew to discover and install plugins from a community-curated index.
• A plugin determines which command path it wishes to implement based on its name, and must be installed in the PATH for it to be executed.
• To write a kubectl plugin, create a standalone executable file that implements the desired command, and install it in the PATH.
• When creating a plugin filename, using underscores instead of dashes does not prevent the command from being invoked with a dash, but it allows for more flexibility in plugin naming.
• To distribute kubectl plugins, consider using Krew, a cross-platform package manager that allows for a single packaging format for all target platforms."""
}
with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))
for row in rows:
    if row["document_title"] in recovered:
        row["summary"] = recovered[row["document_title"]]
        row["generation_status"] = "Generated"
with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
successful = sum(row["generation_status"] == "Generated" for row in rows)
print("Summary evaluation CSV updated.")
print("Successfully generated:", successful, "/", len(rows))
print("Saved to:", CSV_FILE)