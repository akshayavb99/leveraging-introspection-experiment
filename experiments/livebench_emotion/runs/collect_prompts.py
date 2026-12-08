
from pathlib import Path
import json
import re

# Root directory containing all experiment runs
BASE_DIR = Path("experiments/livebench_emotion/runs")

# Output JSON file
OUTPUT_FILE = BASE_DIR / "all_prompts.json"

all_runs = []

# Find both possible filename variations
prompt_files = sorted(
    set(BASE_DIR.rglob("prompts_used.txt"))
)

for file_path in prompt_files:

    print(f"Reading: {file_path}")

    content = file_path.read_text(encoding="utf-8")
    lines = content.splitlines()

    prompts = {}
    current_name = None
    current_lines = []

    for line in lines:

        # Detect section headings such as [REASSURE], [CONTROL]
        match = re.match(r"^\[([A-Z0-9 _-]+)\]$", line.strip())

        if match:
            # Save previous prompt
            if current_name is not None:
                prompts[current_name] = "\n".join(
                    current_lines
                ).strip()

            current_name = match.group(1).lower().strip()
            current_lines = []
            continue

        # Ignore decorative separator lines
        if re.fullmatch(r"[-=]{5,}", line.strip()):
            continue

        # Ignore introductory title lines
        if current_name is None:
            continue

        current_lines.append(line)

    # Save final prompt
    if current_name is not None:
        prompts[current_name] = "\n".join(
            current_lines
        ).strip()

    all_runs.append({
        "run_name": file_path.parent.name,
        "source_file": str(file_path),
        "prompts": prompts
    })

# Write combined JSON
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(all_runs, f, indent=4, ensure_ascii=False)

print("\nCollection complete!")
print(f"Prompt files found: {len(prompt_files)}")
print(f"Runs collected: {len(all_runs)}")
print(f"Output saved to: {OUTPUT_FILE}")
  