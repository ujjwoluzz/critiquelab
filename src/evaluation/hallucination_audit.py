"""
CritiqueLab — Hallucination Audit
Checks generated critiques for mentions of content not present in the input text
(invented names, titles, quoted text, etc.).

Uses the generation samples from eval_generation.py (evaluation/generation_samples.json).

Usage:
    python src/evaluation/hallucination_audit.py
"""
import json
import re
import sys
from pathlib import Path
from collections import Counter

# ── Add project root to sys.path ─────────────────────────────────────────────
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'config.yaml').exists():
            return p
    raise FileNotFoundError('config.yaml not found')

PROJECT_ROOT = find_project_root(Path(__file__).resolve())
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.io import _resolve_path


# Voice-related terms that are expected to appear in critiques (not hallucinations)
EXPECTED_TERMS = {
    "Formalist", "Conceptual", "Emotional", "Critical",
    "Formalism", "Conceptualism", "Emotionalism",
    "Affective",  # emotional voice instruction uses "affective critic"
    "CritiqueLab",
}

# Common English words that get capitalized at sentence start (not proper nouns)
COMMON_STARTERS = {
    "The", "A", "An", "This", "That", "These", "Those", "It", "He", "She",
    "They", "We", "You", "I", "And", "But", "Or", "So", "However", "Therefore",
    "Thus", "Moreover", "Furthermore", "In", "On", "At", "By", "For", "With",
    "From", "To", "Of", "As", "When", "While", "Although", "Because", "Since",
    "If", "There", "Here", "Where", "Why", "How", "What", "Who", "Which",
    "First", "Second", "Third", "Finally", "Lastly", "Next", "Then", "Now",
    "Such", "Both", "Each", "Either", "Neither", "Other", "Another",
    "Like", "Unlike", "Yet", "Still", "Even",
}


def extract_proper_nouns(text):
    """
    Extract potential proper nouns / notable phrases from text.
    Focus on multi-word capitalized phrases (more likely to be real proper nouns).
    """
    notable = set()

    # 1. Multi-word capitalized phrases (e.g., "Sylvia Plath", "Battle of Hastings")
    # Pattern: Capitalized word + space + capitalized word (with optional middle words)
    multi_word = re.findall(
        r'\b([A-Z][a-z]+(?:\s+(?:of\s+|the\s+|de\s+)?[A-Z][a-z]+)+)\b',
        text
    )
    for phrase in multi_word:
        first_word = phrase.split()[0]
        if first_word in COMMON_STARTERS or first_word in EXPECTED_TERMS:
            continue
        notable.add(phrase)

    # 2. Single capitalized words (length > 2, not sentence starters, not expected terms)
    # Be conservative — only flag clearly unusual capitalization
    words = re.findall(r'\b([A-Z][a-z]{2,})\b', text)
    # Get sentence-initial words to exclude
    sentences = re.split(r'[.!?]+', text)
    sentence_initials = set()
    for sent in sentences:
        words_in_sent = sent.strip().split()
        if words_in_sent:
            sentence_initials.add(re.sub(r'[^A-Za-z]', '', words_in_sent[0]))

    for word in words:
        if word in COMMON_STARTERS or word in EXPECTED_TERMS:
            continue
        if word in sentence_initials:
            continue   # likely just sentence-start capitalization
        notable.add(word)

    return notable


def extract_quoted_text(text):
    """Extract quoted phrases from text."""
    # Double quotes
    quoted = re.findall(r'"([^"]{3,80})"', text)
    # Single quotes (but not apostrophes)
    single_quoted = re.findall(r"(?<!\w)'([^']{3,80})'(?!\w)", text)
    return set(quoted + single_quoted)


def main():
    cfg = load_config()

    # Load generation samples from eval #2
    samples_path = _resolve_path("evaluation/generation_samples.json")
    if not samples_path.exists():
        raise FileNotFoundError(
            f"Generation samples not found at {samples_path}.\n"
            "Run eval_generation.py first to produce the samples."
        )

    with open(samples_path, encoding="utf-8") as f:
        samples = json.load(f)

    print(f"Loaded {len(samples)} generation samples from eval_generation.py")
    if len(samples) == 0:
        raise ValueError("No samples to audit.")

    # Audit each sample
    audit_results = []
    n_flagged = 0

    for s in samples:
        input_text = s["input"]
        generated = s["generated"]
        voice = s["voice"]

        # Extract notable content from both
        input_proper = extract_proper_nouns(input_text)
        critique_proper = extract_proper_nouns(generated)
        input_quotes = extract_quoted_text(input_text)
        critique_quotes = extract_quoted_text(generated)

        # Find content in critique NOT in input
        hallucinated_proper = critique_proper - input_proper
        hallucinated_quotes = critique_quotes - input_quotes

        all_hallucinated = sorted(hallucinated_proper | hallucinated_quotes)
        is_flagged = len(all_hallucinated) > 0
        if is_flagged:
            n_flagged += 1

        audit_results.append({
            "id": s.get("id"),
            "voice": voice,
            "input_excerpt": input_text[:300],
            "generated_excerpt": generated[:300],
            "input_proper_nouns": sorted(input_proper),
            "critique_proper_nouns": sorted(critique_proper),
            "input_quoted_text": sorted(input_quotes),
            "critique_quoted_text": sorted(critique_quotes),
            "potentially_hallucinated": all_hallucinated,
            "n_hallucinated": len(all_hallucinated),
            "flagged": is_flagged,
        })

        status = "FLAGGED" if is_flagged else "clean"
        print(f"  [{voice}] {status}: {len(all_hallucinated)} potential hallucination(s)")
        if all_hallucinated:
            print(f"    Terms: {all_hallucinated[:5]}")

    # Aggregate
    total = len(samples)
    hallucination_rate = n_flagged / total if total > 0 else 0.0

    all_flagged_terms = []
    for r in audit_results:
        all_flagged_terms.extend(r["potentially_hallucinated"])
    flagged_counts = Counter(all_flagged_terms).most_common(20)

    # Per-voice breakdown
    per_voice = {}
    for r in audit_results:
        v = r["voice"]
        if v not in per_voice:
            per_voice[v] = {"n": 0, "flagged": 0}
        per_voice[v]["n"] += 1
        if r["flagged"]:
            per_voice[v]["flagged"] += 1

    report = {
        "summary": {
            "n_samples": total,
            "n_flagged": n_flagged,
            "hallucination_rate": float(hallucination_rate),
            "per_voice": {
                v: {
                    "n": d["n"],
                    "flagged": d["flagged"],
                    "rate": float(d["flagged"] / d["n"]) if d["n"] > 0 else 0.0,
                }
                for v, d in per_voice.items()
            },
        },
        "most_common_flagged_terms": [
            {"term": t, "count": c} for t, c in flagged_counts
        ],
        "per_sample_results": audit_results,
        "methodology": {
            "approach": "Proper noun extraction + quoted text overlap analysis",
            "definition": (
                "A critique is flagged if it contains capitalized multi-word phrases, "
                "unusual single-capitalized words, or quoted text that do not appear in "
                "the input text. These are potential hallucinations (invented names, "
                "titles, or quotations)."
            ),
            "exclusions": [
                "Common English sentence starters (The, A, This, etc.)",
                "Voice-related terms (Formalist, Conceptual, Emotional, Critical, Affective)",
                "Words capitalized only at sentence start (by convention)",
            ],
            "limitations": [
                "Simple regex-based extraction, not true NER (named entity recognition).",
                "May produce false positives (e.g., domain terms capitalized by convention).",
                "Does not detect semantic hallucinations (false claims using input vocabulary).",
                f"Small sample size (n={total}) — results are indicative, not statistically robust.",
                "A more rigorous audit would use NLI models or LLM-as-judge approaches.",
            ],
        },
    }

    # Save
    out_dir = _resolve_path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hallucination_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Hallucination Audit Summary")
    print(f"{'='*60}")
    print(f"Samples analyzed: {total}")
    print(f"Flagged: {n_flagged}")
    print(f"Hallucination rate: {hallucination_rate:.1%}")
    print(f"\nPer-voice breakdown:")
    for v, d in per_voice.items():
        rate = d["flagged"] / d["n"] if d["n"] > 0 else 0.0
        print(f"  {v}: {d['flagged']}/{d['n']} flagged ({rate:.1%})")
    if flagged_counts:
        print(f"\nMost common flagged terms:")
        for term, count in flagged_counts[:10]:
            print(f"  {term}: {count}")
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()