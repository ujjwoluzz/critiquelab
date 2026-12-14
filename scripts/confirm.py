import json, collections
from transformers import pipeline

sizes = [50,51,50,50,50,50,50,50,50,50,50,50,50,49,50,22,23]   # runs 01-17
run_of, i = {}, 0
for r, n in enumerate(sizes, 1):
    for _ in range(n):
        run_of[f"synth_{i:03d}"] = r; i += 1

splits = json.load(open("data/processed/splits.json"))
rows = [json.loads(l) for l in open("data/processed/classifier_data.jsonl")]
test = [r for r in rows if splits[r["id"]] == "test"]

to_voice = {"analytical": "formalist", "conceptual": "conceptual",
            "affective": "emotional", "critical": "critical"}
norm = lambda s: to_voice.get(s.lower(), s.lower())

clf = pipeline("text-classification", model="Xang01/critiquelab-voice-classifier",
               truncation=True, max_length=256)
preds = clf([r["text"] for r in test], batch_size=16)

by_run = collections.defaultdict(lambda: [0, 0])
for r, p in zip(test, preds):
    k = run_of[r["id"]]
    by_run[k][1] += 1
    by_run[k][0] += norm(p["label"]) == norm(r["tone"])

for k in sorted(by_run):
    c, n = by_run[k]
    print(f"run_{k:02d}: {c}/{n} correct")