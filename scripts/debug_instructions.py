# Paste this as a temporary debug script: scripts/debug_instructions.py
import json
from pathlib import Path

runs_path = Path("data/raw/runs")
for run_file in sorted(runs_path.glob("run_*.json")):
    with open(run_file, encoding="utf-8") as f:
        examples = json.load(f)
    print(f"\n{run_file.name}:")
    print(f"  {examples[0]['instruction']}")