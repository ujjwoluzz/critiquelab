#!/usr/bin/env python3
"""
CritiqueLab — Fix Script Part 2
Handles the remaining manual steps after fix_critiquelab.py:

  Fix 4: Patch train.py to load canonical splits.json (replaces train_test_split)
         and update ToneDataset to use 'voice' instead of 'tone'
  Fix 5: Rename predict_tone -> predict_voice in src/classifier/predict.py
         and update all call sites across the codebase
  Fix 6: Remove tone_label from generate.py, prompts.py, app.py
         (the tone suffix was redundant with voice — see the voice/tone finding)

Creates timestamped backups before modifying anything.
Safe to re-run (idempotent).

Usage (from project root):
    python fix_critiquelab_part2.py              # run all three fixes
    python fix_critiquelab_part2.py --check      # dry-run, report what would change
    python fix_critiquelab_part2.py --only 4     # run only fix 4
    python fix_critiquelab_part2.py --only 4,5   # run fixes 4 and 5

Run AFTER fix_critiquelab.py (which relabeled the data and patched encodings).
"""

import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

PROJECT_ROOT = Path.cwd()

BACKUP_DIR = PROJECT_ROOT / "backups" / datetime.now().strftime("%Y%m%d_%H%M%S_part2")

# Files to scan for predict_tone references (Fix 5 call-site updates)
PREDICT_TONE_TARGETS = [
    "src/classifier/predict.py",
    "src/evaluation/eval_classifier.py",
    "src/evaluation/eval_generation.py",
    "src/evaluation/baseline_compare.py",
    "src/evaluation/voice_fidelity.py",
    "src/model/generate.py",
    "src/model/finetune.py",
    "app.py",
]

# Files to scan for tone_label references (Fix 6)
TONE_LABEL_TARGETS = [
    "src/model/generate.py",
    "src/utils/prompts.py",
    "app.py",
    "src/evaluation/eval_generation.py",
    "src/evaluation/baseline_compare.py",
    "src/evaluation/voice_fidelity.py",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def banner(text, char="=", width=72):
    print(f"\n{char * width}")
    print(text.center(width))
    print(f"{char * width}\n")


def backup_file(path: Path) -> bool:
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


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1252")


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


# ── Fix 4: Patch train.py to use splits.json + voice field ────────────────────

# The replacement for the split_records function (or equivalent train_test_split
# block). We match a few common shapes and replace the whole function.
SPLIT_RECORDS_REPLACEMENT = '''def split_records(records):
    """Load canonical splits from splits.json.

    Do NOT re-derive splits with train_test_split — the canonical splits were
    created by scripts/build_dataset.py and are shared with notebook 03 (LLaMA
    fine-tuning) and every eval script. Re-deriving here would break
    train/test alignment across the pipeline.
    """
    import json as _json
    splits_path = PROJECT_ROOT / cfg["data"]["splits_file"]
    with open(splits_path, encoding="utf-8") as f:
        splits = _json.load(f)

    df = pd.DataFrame(records)
    df["split"] = df["id"].map(splits)
    assert df["split"].notna().all(), (
        f"Some records missing from {splits_path.name} — rerun build_dataset.py"
    )
    train = df[df["split"] == "train"].to_dict("records")
    val   = df[df["split"] == "val"].to_dict("records")
    test  = df[df["split"] == "test"].to_dict("records")
    return train, val, test'''


def fix4_train_split(dry_run: bool = False) -> bool:
    banner("FIX 4: Patch train.py — use splits.json + voice field")

    train_path = PROJECT_ROOT / "src" / "classifier" / "train.py"
    if not train_path.exists():
        print(f"  SKIP (not found): {train_path}")
        print("  If you train via notebook 02 only, this fix is not needed.")
        return True

    content = read_text(train_path)

    # --- Part A: Replace the split_records function (if present) ---
    # Match: def split_records(...) ... up to the next top-level def/class/EOF.
    # We use a regex that captures the function and its body (indented lines).
    split_fn_pattern = re.compile(
        r'^def split_records\([^)]*\)[^\n]*:\n'
        r'(?:    [^\n]*\n|        [^\n]*\n|            [^\n]*\n|                [^\n]*\n)*',
        re.MULTILINE,
    )

    has_split_fn = bool(split_fn_pattern.search(content))
    has_tts = "train_test_split" in content
    already_patched = "splits.json" in content or "load_splits" in content

    changes = []

    if has_split_fn:
        if already_patched and not has_tts:
            print("  split_records already uses splits.json. OK.")
        else:
            changes.append("replace split_records function with splits.json version")
    elif has_tts:
        changes.append("train_test_split found outside split_records — manual review needed")
    else:
        print("  No split_records function and no train_test_split found in train.py.")
        print("  If the file doesn't do its own splitting, nothing to patch here.")

    # --- Part B: Update ToneDataset / label mapping to use 'voice' not 'tone' ---
    # Common patterns:
    #   r["tone"]               -> r["voice"]
    #   df["tone"]              -> df["voice"]
    #   records[i]["tone"]      -> records[i]["voice"]
    #   self.records[idx]["tone"] -> self.records[idx]["voice"]
    #   .map(LABEL2ID) on tone  -> .map(LABEL2ID) on voice
    # We do NOT touch the word "tone" in comments/docstrings that refer to the
    # old concept — only field accesses. Use targeted replacements.

    tone_field_uses = []
    # Pattern: ['tone'] or ["tone"] as a dict/df key access
    for pat in [
        (r"r\[['\"]tone['\"]\]", 'r["voice"]'),
        (r"df\[['\"]tone['\"]\]", 'df["voice"]'),
        (r"records\[.*?\]\[['\"]tone['\"]\]", None),  # contextual, handle below
    ]:
        if pat[1] is None:
            if re.search(r"records\[.*?\]\[['\"]tone['\"]\]", content):
                tone_field_uses.append("records[...]['tone']")
        else:
            if re.search(pat[0], content):
                tone_field_uses.append(pat[0])

    # Also catch: df['label'] = df['tone'].map(...)  -> df['voice'].map(...)
    if re.search(r"df\[['\"]tone['\"]\]\.map", content):
        if "df['voice'].map" not in content and 'df["voice"].map' not in content:
            tone_field_uses.append("df['tone'].map -> df['voice'].map")

    # catch: self.records[idx]['tone']
    if re.search(r"self\.\w+\[.*?\]\[['\"]tone['\"]\]", content):
        tone_field_uses.append("self.<coll>[...]['tone']")

    if tone_field_uses:
        changes.append(f"update tone field accesses to voice ({len(tone_field_uses)} patterns)")

    if not changes:
        print("  No changes needed in train.py.")
        return True

    print(f"  Planned changes: {changes}")

    if dry_run:
        print("  [DRY RUN] No files modified.")
        return True

    backup_file(train_path)

    # Apply Part A: replace split_records function
    if has_split_fn and not (already_patched and not has_tts):
        new_content, n = split_fn_pattern.subn(
            SPLIT_RECORDS_REPLACEMENT + "\n", content, count=1
        )
        if n > 0:
            content = new_content
            print(f"  Replaced split_records function ({n} match)")

    # Apply Part B: tone -> voice field accesses
    # r['tone'] / r["tone"]  -> r["voice"]
    content, n1 = re.subn(r"r\[['\"]tone['\"]\]", 'r["voice"]', content)
    # df['tone'] / df["tone"]  -> df["voice"]
    content, n2 = re.subn(r"df\[['\"]tone['\"]\]", 'df["voice"]', content)
    # records[...]['tone'] -> records[...]['voice']  (any indexer)
    content, n3 = re.subn(
        r"(records\[[^\]]+\])\[['\"]tone['\"]\]", r'\1["voice"]', content
    )
    # self.<attr>[...]['tone'] -> self.<attr>[...]['voice']
    content, n4 = re.subn(
        r"(self\.\w+\[[^\]]+\])\[['\"]tone['\"]\]", r'\1["voice"]', content
    )
    total_field = n1 + n2 + n3 + n4
    if total_field:
        print(f"  Updated {total_field} tone->voice field access(es) "
              f"(r:{n1} df:{n2} records:{n3} self:{n4})")

    write_text(train_path, content)
    print(f"  Wrote {train_path.relative_to(PROJECT_ROOT)}")
    return True


# ── Fix 5: Rename predict_tone -> predict_voice across the codebase ───────────

def fix5_predict_rename(dry_run: bool = False) -> bool:
    banner("FIX 5: Rename predict_tone -> predict_voice (definition + call sites)")

    total_changes = 0
    files_changed = 0

    for rel in PREDICT_TONE_TARGETS:
        path = PROJECT_ROOT / rel
        if not path.exists():
            print(f"  SKIP (not found): {rel}")
            continue

        content = read_text(path)
        original = content

        # Count occurrences using word boundaries so we don't match substrings
        # like 'predict_tones' or 'predict_tone_label'. \b ensures we only match
        # the standalone identifier 'predict_tone'.
        matches = re.findall(r'\bpredict_tone\b', content)
        count = len(matches)
        if count == 0:
            print(f"  OK (no predict_tone references): {rel}")
            continue

        if dry_run:
            print(f"  [DRY RUN] Would rename {count} predict_tone -> predict_voice in {rel}")
            total_changes += count
            continue

        backup_file(path)
        content = re.sub(r'\bpredict_tone\b', 'predict_voice', content)
        write_text(path, content)
        print(f"  Renamed {count} predict_tone -> predict_voice in {rel}")
        total_changes += count
        files_changed += 1

    print(f"\n  Total: {total_changes} rename(s) across {files_changed} file(s)")
    if total_changes == 0:
        print("  (No predict_tone references found anywhere — already done?)")
    return True


# ── Fix 6: Remove tone_label from generate.py, prompts.py, app.py ────────────

def fix6_remove_tone_label(dry_run: bool = False) -> bool:
    banner("FIX 6: Remove tone_label parameter and suffix (voice-only conditioning)")

    total_changes = 0
    files_changed = 0

    for rel in TONE_LABEL_TARGETS:
        path = PROJECT_ROOT / rel
        if not path.exists():
            print(f"  SKIP (not found): {rel}")
            continue

        content = read_text(path)
        original = content
        changes_in_file = []

        # --- Pattern 1: the tone suffix string in format_critique_prompt ---
        # Matches things like:
        #   prompt += f" The detected tone of this text is {tone_label}."
        #   prompt += f"\\nThe detected tone of this text is {tone_label}."
        #   prompt += f" The detected tone is {tone_label}."
        # We remove the whole statement.
        suffix_patterns = [
            # f-string with various openings
            r'\s*prompt\s*\+=\s*f["\']\s*(?:\\n)?\s*The detected tone(?: of this text)? is \{tone_label\}\.?\s*["\']\s*\n',
            r'\s*prompt\s*\+=\s*["\']\s*(?:\\n)?\s*The detected tone(?: of this text)? is ["\']\s*\+\s*\w+\s*\+\s*["\']\.?["\']\s*\n',
        ]
        for pat in suffix_patterns:
            new, n = re.subn(pat, '\n', content)
            if n:
                content = new
                changes_in_file.append(f"removed tone suffix ({n})")

        # --- Pattern 2: tone_label parameter in function signatures ---
        # def format_critique_prompt(text, voice, tone_label=None): ->
        # def format_critique_prompt(text, voice):
        sig_patterns = [
            # tone_label=None or tone_label as last param
            r',\s*tone_label\s*=\s*None',
            r',\s*tone_label\s*=\s*["\'][^"\']*["\']',
            r',\s*tone_label(?=\s*[:\)])',  # typed or last
            # tone_label as first/only param after self
            r'def\s+(\w+)\s*\(([^)]*),\s*tone_label([^)]*)\)',
        ]
        for pat in sig_patterns:
            if pat.startswith('def'):
                def new_sig(m):
                    return f'def {m.group(1)}({m.group(2)}{m.group(3)})'
                new, n = re.subn(pat, new_sig, content)
            else:
                new, n = re.subn(pat, '', content)
            if n:
                content = new
                changes_in_file.append(f"removed tone_label param ({n})")

        # --- Pattern 3: tone_label=... keyword args at call sites ---
        # format_critique_prompt(text, voice, tone_label=x) ->
        # format_critique_prompt(text, voice)
        call_patterns = [
            r',\s*tone_label\s*=\s*[^,)\s]+',      # tone_label=predicted_tone
            r',\s*tone_label\s*=\s*[^,)]+',         # tone_label="analytical"
            r'tone_label\s*=\s*[^,)]+,\s*',         # tone_label=x, other=
            r',\s*tone_label\s*=\s*None',
        ]
        for pat in call_patterns:
            new, n = re.subn(pat, '', content)
            if n:
                content = new
                changes_in_file.append(f"removed tone_label kwarg ({n})")

        # --- Pattern 4: standalone tone_label variable usage ---
        # tone_label = predict_voice(...)  -> remove the line entirely
        # predicted_tone = predict_voice(...) -> keep but rename? No, leave for manual.
        # We only remove lines that assign TO tone_label.
        assign_pattern = re.compile(
            r'^[ \t]*tone_label\s*=\s*[^\n]*\n', re.MULTILINE
        )
        new, n = assign_pattern.subn('', content)
        if n:
            content = new
            changes_in_file.append(f"removed tone_label assignment ({n})")

        # --- Pattern 5: references like "if tone_label:" or "tone_label and" ---
        # These are guards. Removing the param makes them NameError. We replace
        # the guard with the truthy branch (since tone is gone, the suffix was
        # always meant to be added — but we removed the suffix, so the guard
        # is moot). Simplest: remove "if tone_label:" guards around the suffix
        # block. This is handled by Pattern 1 already (the suffix is gone).
        # Any remaining "tone_label" bare references -> flag for manual review.
        remaining = content.count("tone_label")
        if remaining:
            changes_in_file.append(f"WARNING: {remaining} tone_label reference(s) remain — manual review")

        if content == original:
            print(f"  OK (no tone_label patterns matched): {rel}")
            continue

        if dry_run:
            print(f"  [DRY RUN] Would change {rel}: {changes_in_file}")
            total_changes += len(changes_in_file)
            continue

        backup_file(path)
        write_text(path, content)
        print(f"  Patched {rel}: {changes_in_file}")
        total_changes += len(changes_in_file)
        files_changed += 1

    print(f"\n  Total: {total_changes} change(s) across {files_changed} file(s)")
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="CritiqueLab fix script part 2")
    parser.add_argument("--check", action="store_true",
                        help="Dry-run: report what would change, modify nothing")
    parser.add_argument("--only", type=str, default=None,
                        help='Comma-separated fix numbers to run (e.g. "4,5")')
    args = parser.parse_args()

    dry_run = args.check

    fixes = {4, 5, 6}
    if args.only:
        try:
            fixes = {int(x) for x in args.only.split(",")}
        except ValueError:
            print("Invalid --only value. Use comma-separated integers like '4,5'.")
            sys.exit(1)
        invalid = fixes - {4, 5, 6}
        if invalid:
            print(f"Unknown fix number(s): {invalid}. Valid: 4, 5, 6.")
            sys.exit(1)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Mode: {'DRY RUN (--check)' if dry_run else 'APPLY'}")
    print(f"Fixes to run: {sorted(fixes)}")
    if not dry_run:
        print(f"Backups will be saved to: {BACKUP_DIR}")

    ok = True
    if 4 in fixes:
        ok = fix4_train_split(dry_run) and ok
    if 5 in fixes:
        ok = fix5_predict_rename(dry_run) and ok
    if 6 in fixes:
        ok = fix6_remove_tone_label(dry_run) and ok

    banner("SUMMARY", char="-")
    if dry_run:
        print("  Dry run complete. Re-run without --check to apply changes.")
    else:
        print("  Fixes applied. Backups saved in:")
        print(f"    {BACKUP_DIR}")
        print()
        print("  NEXT STEPS:")
        print("  1. Review any 'manual review' warnings in the output above.")
        print("  2. Update config.yaml classifier.labels to:")
        print('       ["formalist", "conceptual", "emotional", "critical"]')
        print("     (if fix_critiquelab.py couldn't auto-update it).")
        print("  3. Run notebook 02 (02_voice_classifier.ipynb) in Colab to retrain.")
        print("  4. Push the retrained classifier to HF Hub.")
        print("  5. Run Phase 6 evaluation.")

    if not ok:
        print("\n  WARNING: some steps did not complete. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
