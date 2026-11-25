# scripts/generate_dummy_data.py
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TONES = ["analytical", "conceptual", "affective", "critical"]
VOICES = ["formalist", "conceptual", "emotional"]
SOURCES = ["LRB", "Paris Review", "Public Domain"]

# 1. Base corpus (critiques.jsonl)
critiques = []
for i in range(50):
    tone = random.choice(TONES)
    text = f"This is a dummy creative text example number {i}. It contains words that will be analyzed by the classifier."
    source = random.choice(SOURCES)
    critiques.append({
        "id": f"item_{i:03d}",
        "text": text,
        "tone": tone,
        "source": source
    })

with open(DATA_DIR / "critiques.jsonl", "w") as f:
    for c in critiques:
        f.write(json.dumps(c) + "\n")

# 2. Classifier data (classifier_data.jsonl)
with open(DATA_DIR / "classifier_data.jsonl", "w") as f:
    for c in critiques:
        f.write(json.dumps({"id": c["id"], "text": c["text"], "tone": c["tone"]}) + "\n")

# 3. Instruction triples (instruction_triples.jsonl)
with open(DATA_DIR / "instruction_triples.jsonl", "w") as f:
    for i, c in enumerate(critiques[:30]): # 30 triples is enough for testing
        voice = random.choice(VOICES)
        triple = {
            "id": f"triple_{i:03d}",
            "instruction": f"Provide a {voice} critique of the following text.",
            "input": c["text"],
            "output": f"This is a dummy {voice} critique. The text uses basic vocabulary and lacks structural depth.",
            "voice": voice
        }
        f.write(json.dumps(triple) + "\n")

# 4. Splits (splits.json)
splits = {}
for i, c in enumerate(critiques):
    if i < 40: split = "train"
    elif i < 45: split = "val"
    else: split = "test"
    splits[c["id"]] = split

# Add triples to splits
for i, t in enumerate([c for c in critiques[:30]]):
    if i < 24: split = "train"
    elif i < 27: split = "val"
    else: split = "test"
    splits[f"triple_{i:03d}"] = split

with open(DATA_DIR / "splits.json", "w") as f:
    json.dump(splits, f, indent=4)

print(f"Dummy data generated in {DATA_DIR}")