#!/usr/bin/env python3
"""
CritiqueLab — Consolidated Fix Script
Handles three blocking issues identified in the code audit:

  Fix 1: Relabel classifier_data.jsonl (tone → voice) + update config.yaml labels
  Fix 2: Add encoding='utf-8' to open() calls across the codebase
  Fix 3: Patch train.py to use canonical splits.json (+ guidance for notebook 02)

Creates timestamped backups before modifying anything.
Safe to re-run (idempotent — skips already-fixed files).

Usage (from project root):
    python fix_critiquelab.py              # run all three fixes
    python fix_critiquelab.py --check      # dry-run, report what would change
    python fix_critiquelab.py --only 1     # run only fix 1
    python fix_critiquelab.py --only 2,3   # run fixes 2 and 3

Works on Windows (conda env) and Linux/Colab. Run from the project root
(the directory containing config.yaml, src/, data/).
"""

import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

# Resolved against the current working directory (run from project root).
PROJECT_ROOT = Path.cwd()

# Tone → Voice relabeling map (Issue 1)
TONE_TO_VOICE = {
    "analytical": "formalist",
    "affective":  "emotional",
    "conceptual": "conceptual",
    "critical":   "critical",
}

# Files to scan for open() calls missing encoding= (Issue 2)
ENCODING_TARGETS = [
    "src/utils/io.py",
    "src/utils/config.py",
    "src/utils/prompts.py",
    "src/utils/labels.py",
    "src/classifier/train.py",
    "src/classifier/predict.py",
    "src/model/finetune.py",
    "src/model/generate.py",
    "src/evaluation/eval_classifier.py",
    "src/evaluation/eval_generation.py",
    "src/evaluation/baseline_compare.py",
    "src/evaluation/voice_fidelity.py",
    "scripts/build_dataset.py",  # already correct, but verify
]

# Backup directory (timestamped)
BACKUP_DIR = PROJECT_ROOT / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Helpers ───────────────────────────────────────────────────────────────────

def banner(text, char="=", width=72):
    print(f"\n{char * width}")
    print(text.center(width))
    print(f"{char * width}\n")


def backup_file(path: Path) -> bool:
    """Copy a file to the backup directory, preserving relative structure."""
    if not path.exists():
        print(f"  SKIP (not found): {path}")
        return False
    try:
        rel = path.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = Path(path.name)
    dest = BACKUP_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    print(f"  Backed up: {rel}")
    return True


# ── open() call patching (Issue 2) ────────────────────────────────────────────

def find_open_calls(content: str):
    """
    Yield (start, end, inner_text) for every open(...) call that appears in
    actual code (not inside a string literal or a comment). end is the index
    just after the closing paren; inner_text is between parens.

    Single-pass scanner that tracks string and comment state throughout, so
    the text 'open(' inside a string literal is not mistaken for a call.
    """
    i = 0
    n = len(content)
    in_str = None        # active string quote char, or None
    in_comment = False   # True inside a # ... line comment
    while i < n:
        ch = content[i]
        if in_comment:
            if ch == "\n":
                in_comment = False
            i += 1
            continue
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        # Not in a string or comment.
        if ch == "#":
            in_comment = True
            i += 1
            continue
        if ch in ("'", '"'):
            in_str = ch
            i += 1
            continue
        if content.startswith("open(", i):
            start = i
            depth = 1
            j = i + 5
            inner_in_str = None
            while j < n and depth > 0:
                c = content[j]
                if inner_in_str:
                    if c == "\\":
                        j += 2
                        continue
                    if c == inner_in_str:
                        inner_in_str = None
                else:
                    if c in ("'", '"'):
                        inner_in_str = c
                    elif c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                j += 1
            if depth != 0:
                # Unbalanced; skip this occurrence.
                i += 5
                continue
            inner = content[start + 5 : j - 1]
            yield start, j, inner
            i = j
            continue
        i += 1


def patch_open_calls(content: str) -> str:
    """
    Add encoding="utf-8" to open(...) calls that lack it and are not binary mode.
    Returns the patched content. Idempotent.
    """
    out = []
    last = 0
    for start, end, inner in find_open_calls(content):
        out.append(content[last:start])
        call = content[start:end]
        already_has_encoding = "encoding" in call
        is_binary = bool(re.search(r"['\"](?:wb|rb|ab)['\"]", call))
        if already_has_encoding or is_binary or not inner.strip():
            out.append(call)
        else:
            out.append(f'open({inner}, encoding="utf-8")')
        last = end
    out.append(content[last:])
    return "".join(out)


def count_open_without_encoding(content: str) -> int:
    count = 0
    for _, _, inner in find_open_calls(content):
        call_region = inner
        if (
            "encoding" not in call_region
            and not re.search(r"['\"](?:wb|rb|ab)['\"]", call_region)
            and inner.strip()
        ):
            count += 1
    return count


# ── Fix 1: Relabel classifier_data.jsonl + config.yaml ────────────────────────

def fix1_relabel_classifier(dry_run: bool = False) -> bool:
    banner("FIX 1: Relabel classifier_data.jsonl (tone → voice)")

    clf_path = PROJECT_ROOT / "data" / "processed" / "classifier_data.jsonl"
    if not clf_path.exists():
        print(f"  ERROR: {clf_path} not found")
        return False

    # Read records (force utf-8)
    records = []
    with open(clf_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"  Loaded {len(records)} records")

    if not records:
        print("  ERROR: no records found")
        return False

    sample = records[0]
    if "voice" in sample and "tone" not in sample:
        print("  Already relabeled (has 'voice' field, no 'tone' field). Skipping.")
        return True

    if "tone" not in sample:
        print(f"  ERROR: records have neither 'tone' nor 'voice'. Keys: {list(sample.keys())}")
        return False

    before = Counter(r.get("tone") for r in records)
    print(f"  Before — tone distribution: {dict(before)}")

    if dry_run:
        after = Counter(TONE_TO_VOICE.get(t, t) for t in before.elements())
        print(f"  [DRY RUN] After — voice distribution: {dict(after)}")
        return True

    backup_file(clf_path)

    unknown = []
    for r in records:
        old = r.pop("tone")
        if old in TONE_TO_VOICE:
            r["voice"] = TONE_TO_VOICE[old]
        else:
            unknown.append((r.get("id"), old))
            r["voice"] = old  # leave as-is, report

    if unknown:
        print(f"  WARNING: {len(unknown)} records had unknown tone values:")
        for rid, val in unknown[:10]:
            print(f"    id={rid}  tone='{val}'")

    with open(clf_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    after = Counter(r["voice"] for r in records)
    print(f"  After — voice distribution: {dict(after)}")
    print(f"  Wrote {len(records)} records → data/processed/classifier_data.jsonl")
    return True


def update_config_labels(dry_run: bool = False) -> bool:
    banner("CONFIG: Update classifier.labels in config.yaml")

    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        print(f"  SKIP (not found): {cfg_path}")
        return False

    content = cfg_path.read_text(encoding="utf-8")

    new_labels_dq = '["formalist", "conceptual", "emotional", "critical"]'
    new_labels_sq = "['formalist', 'conceptual', 'emotional', 'critical']"
    old_variants = [
        '["analytical", "conceptual", "affective", "critical"]',
        "['analytical', 'conceptual', 'affective', 'critical']",
        '["analytical","conceptual","affective","critical"]',
    ]

    if new_labels_dq in content or new_labels_sq in content:
        print("  config.yaml already has voice labels. Skipping.")
        return True

    matched = any(v in content for v in old_variants)
    if not matched:
        print("  Could not find the expected tone-labels string in config.yaml.")
        print("  Please manually set classifier.labels to:")
        print(f"    labels: {new_labels_dq}")
        return True

    if dry_run:
        print(f"  [DRY RUN] Would replace labels with: {new_labels_dq}")
        return True

    backup_file(cfg_path)
    for v in old_variants:
        if v in content:
            content = content.replace(v, new_labels_dq)
    cfg_path.write_text(content, encoding="utf-8")
    print(f"  Updated labels to: {new_labels_dq}")
    return True


# ── Fix 2: Add encoding='utf-8' to open() calls ───────────────────────────────

def fix2_encoding(dry_run: bool = False) -> bool:
    banner("FIX 2: Add encoding='utf-8' to open() calls")

    total_patched = 0
    files_changed = 0
    files_seen = 0

    for rel in ENCODING_TARGETS:
        path = PROJECT_ROOT / rel
        if not path.exists():
            print(f"  SKIP (not found): {rel}")
            continue

        files_seen += 1
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # File might be cp1252 on Windows; try that as a fallback for reading,
            # but we will still write utf-8.
            content = path.read_text(encoding="cp1252")

        before_count = count_open_without_encoding(content)
        patched = patch_open_calls(content)
        after_count = count_open_without_encoding(patched)
        changed = patched != content

        if not changed:
            print(f"  OK (no changes needed): {rel}")
            continue

        if dry_run:
            print(f"  [DRY RUN] Would patch {before_count - after_count} open() call(s) in {rel}")
        else:
            backup_file(path)
            path.write_text(patched, encoding="utf-8")
            print(f"  Patched {before_count - after_count} open() call(s) in {rel}")

        total_patched += before_count - after_count
        files_changed += 1

    print(f"\n  Total: patched {total_patched} open() call(s) across {files_changed} file(s) "
          f"(of {files_seen} found)")
    return True


# ── Fix 3: Use splits.json in train.py ────────────────────────────────────────

def fix3_split_train(dry_run: bool = False) -> bool:
    banner("FIX 3: Use canonical splits.json in train.py (and notebook 02)")

    train_path = PROJECT_ROOT / "src" / "classifier" / "train.py"
    found = train_path.exists()
    if found:
        content = train_path.read_text(encoding="utf-8")
    else:
        content = ""

    uses_splits = "splits.json" in content or "load_splits" in content
    uses_tts = "train_test_split" in content
    has_split_fn = "split_records" in content or "def split" in content

    if found and uses_splits and not uses_tts:
        print("  train.py already uses splits.json and has no train_test_split. OK.")
        return True

    if not found:
        print(f"  SKIP (not found): {train_path}")
        print("  If you train the classifier via notebook 02 instead, apply the")
        print("  guidance below to that notebook.")
    else:
        if uses_tts:
            print(f"  train.py still calls train_test_split — needs manual patching.")
        elif has_split_fn:
            print(f"  train.py has a split function but no train_test_split — review needed.")

        # Back up even if we don't auto-patch, so the original is preserved.
        if not dry_run:
            backup_file(train_path)

    # Provide the exact replacement snippet. We don't auto-replace because the
    # surrounding code (variable names, DataFrame construction) varies, and a
    # blind regex replacement could break the file.
    print()
    print("  RECOMMENDED REPLACEMENT (apply by hand):")
    print()
    print("  1) Add near the top of train.py:")
    print("       import json")
    print("       from src.utils.io import load_splits")
    print()
    print("  2) Replace the split_records() function / train_test_split calls with:")
    print("       splits = load_splits()            # loads data/processed/splits.json")
    print('       df["split"] = df["id"].map(splits)')
    print('       train_df = df[df["split"] == "train"].reset_index(drop=True)')
    print('       val_df   = df[df["split"] == "val"].reset_index(drop=True)')
    print('       test_df  = df[df["split"] == "test"].reset_index(drop=True)')
    print()
    print("  3) In notebook 02 (02_train_classifier.ipynb), apply the same change")
    print("     to the cell that calls train_test_split. After fixing:")
    print("       - Retrain the classifier in Colab on the canonical split.")
    print("       - Re-push to Hugging Face Hub (overwrite the existing repo).")
    print("       - Re-run Phase 3 metrics; they should now match Phase 6 numbers.")

    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="CritiqueLab consolidated fix script")
    parser.add_argument("--check", action="store_true",
                        help="Dry-run: report what would change, modify nothing")
    parser.add_argument("--only", type=str, default=None,
                        help='Comma-separated fix numbers to run (e.g. "1,3")')
    args = parser.parse_args()

    dry_run = args.check

    fixes = {1, 2, 3}
    if args.only:
        try:
            fixes = {int(x) for x in args.only.split(",")}
        except ValueError:
            print("Invalid --only value. Use comma-separated integers like '1,3'.")
            sys.exit(1)
        invalid = fixes - {1, 2, 3}
        if invalid:
            print(f"Unknown fix number(s): {invalid}. Valid: 1, 2, 3.")
            sys.exit(1)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Mode: {'DRY RUN (--check)' if dry_run else 'APPLY'}")
    print(f"Fixes to run: {sorted(fixes)}")
    if not dry_run:
        print(f"Backups will be saved to: {BACKUP_DIR}")

    ok = True
    if 1 in fixes:
        ok = fix1_relabel_classifier(dry_run) and ok
        ok = update_config_labels(dry_run) and ok
    if 2 in fixes:
        ok = fix2_encoding(dry_run) and ok
    if 3 in fixes:
        ok = fix3_split_train(dry_run) and ok

    banner("SUMMARY", char="-")
    if dry_run:
        print("  Dry run complete. Re-run without --check to apply changes.")
    else:
        print("  Fixes applied. Backups saved in:")
        print(f"    {BACKUP_DIR}")
        print()
        print("  NEXT STEPS:")
        print("  1. Apply the train.py / notebook 02 split fix by hand (see Fix 3 output).")
        print("  2. Retrain the classifier in Colab on the canonical split; re-push to HF Hub.")
        print("  3. Update predict.py: rename predict_tone -> predict_voice (returns voice labels).")
        print("  4. Update generate.py + format_critique_prompt: drop the tone_label parameter")
        print("     and its ' The detected tone of this text is X.' suffix.")
        print("  5. Run Phase 6 evaluation (eval_classifier, eval_generation, voice_fidelity).")

    if not ok:
        print("\n  WARNING: some steps did not complete. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
