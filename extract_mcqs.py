"""
extract_mcqs.py
───────────────
Extracts MCQs from text-based PDFs (like Vajiram & Ravi test papers)
and saves them to mcq_style.json so the chatbot can learn the style.

Usage:
    python extract_mcqs.py --pdf your_mcq_file.pdf --pages 1-9
    python extract_mcqs.py --pdf your_mcq_file.pdf          # all pages
"""

import fitz          # PyMuPDF
import json
import re
import os
import argparse


# ─────────────────────────────────────────────────────────────
# TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path, page_range=None):
    """Extract raw text from PDF pages."""
    doc   = fitz.open(pdf_path)
    total = len(doc)
    print(f"PDF has {total} pages")

    if page_range:
        start, end = page_range
        pages = range(max(0, start - 1), min(end, total))
    else:
        pages = range(total)

    full_text = ""
    for i in pages:
        page_text = doc[i].get_text()
        full_text += f"\n\n===PAGE {i+1}===\n\n" + page_text

    return full_text


# ─────────────────────────────────────────────────────────────
# MCQ PARSER
# ─────────────────────────────────────────────────────────────
def parse_mcqs(text):
    """
    Parse MCQs from extracted PDF text.
    Handles all common UPSC question formats:

    Format 1 — Direct single answer:
        1. Which of the following...?
        (a) Option A  (b) Option B  (c) Option C  (d) Option D

    Format 2 — Consider the following statements:
        1. Statement 1
        2. Statement 2
        Which of the above...?
        (a) 1 only  (b) 2 only  (c) Both  (d) Neither

    Format 3 — Statement I / Statement II (assertion-reason):
        Statement-I: ...
        Statement-II: ...
        Which one of the following is correct...?
        (a) Both correct, II explains I
        (b) Both correct, II does not explain I
        ...

    Format 4 — Match the pairs:
        1. Item A    Column B
        How many pairs are correctly matched?
        (a) Only one  (b) Only two  (c) Only three  (d) All four
    """

    mcqs = []

    # Split by question numbers — matches "1.", "2.", ..., "100."
    # Must be at start of line or after newline
    question_pattern = re.compile(
        r'(?:^|\n)\s*(\d{1,3})\.\s+(.+?)(?=\n\s*\d{1,3}\.\s+|\Z)',
        re.DOTALL
    )

    matches = list(question_pattern.finditer(text))
    print(f"Found {len(matches)} potential questions")

    for match in matches:
        q_num  = int(match.group(1))
        q_body = match.group(2).strip()

        # Skip header/instruction numbers (page numbers, etc.)
        if q_num > 150:
            continue

        # Extract options (a), (b), (c), (d)
        option_pattern = re.compile(
            r'\(([abcd])\)\s*(.+?)(?=\([abcd]\)|\Z)',
            re.DOTALL | re.IGNORECASE
        )
        option_matches = list(option_pattern.finditer(q_body))

        if len(option_matches) < 4:
            continue   # not a valid MCQ — skip

        # Build options list
        options = []
        for om in option_matches:
            letter = om.group(1).upper()
            text   = om.group(2).strip()
            text   = re.sub(r'\s+', ' ', text)   # collapse whitespace
            options.append(f"{letter}) {text}")

        # Extract question text (everything before first option)
        first_opt_pos = option_matches[0].start()
        q_text        = q_body[:first_opt_pos].strip()
        q_text        = re.sub(r'\s+', ' ', q_text)

        # Skip if question text too short
        if len(q_text) < 20:
            continue

        # Detect question type
        q_lower = q_text.lower()
        if "statement" in q_lower and ("statement-i" in q_lower or "statement–i" in q_lower):
            q_type = "assertion_reason"
        elif "consider the following" in q_lower and "pair" in q_lower:
            q_type = "match_pairs"
        elif "consider the following" in q_lower and "statement" in q_lower:
            q_type = "multi_statement"
        elif "how many" in q_lower:
            q_type = "how_many"
        elif "which one of the following" in q_lower:
            q_type = "single_correct"
        elif "which of the following" in q_lower:
            q_type = "multi_correct"
        elif "select the correct" in q_lower:
            q_type = "select_correct"
        else:
            q_type = "general"

        mcq = {
            "q_num":   q_num,
            "q":       q_text,
            "options": options,
            "answer":  "A",        # placeholder — answer key not in question paper
            "type":    q_type,
            "source":  "Vajiram & Ravi Prelims Test Series 2025"
        }
        mcqs.append(mcq)

    return mcqs


# ─────────────────────────────────────────────────────────────
# STYLE ANALYSER
# ─────────────────────────────────────────────────────────────
def analyse_style(mcqs):
    """Extract style patterns from the MCQs."""
    from collections import Counter

    type_counts = Counter(m["type"] for m in mcqs)

    # Find common question starters
    starters = []
    for m in mcqs:
        q = m["q"].lower()
        if q.startswith("consider the following"):
            starters.append("consider_following")
        elif q.startswith("which one of the following"):
            starters.append("which_one")
        elif q.startswith("which of the following"):
            starters.append("which_of")
        elif q.startswith("with reference to"):
            starters.append("with_reference")
        elif q.startswith("in the context"):
            starters.append("in_context")
        else:
            starters.append("other")

    starter_counts = Counter(starters)

    style = {
        "total_questions": len(mcqs),
        "question_types":  dict(type_counts),
        "question_starters": dict(starter_counts),
        "avg_question_length": int(sum(len(m["q"]) for m in mcqs) / max(len(mcqs), 1)),
        "avg_option_length":   int(sum(len(o) for m in mcqs for o in m["options"]) / max(sum(len(m["options"]) for m in mcqs), 1)),
        "source": "Vajiram & Ravi Prelims Test Series 2025"
    }
    return style


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Extract MCQs from UPSC test PDF")
    parser.add_argument("--pdf",    required=True,  help="Path to PDF file")
    parser.add_argument("--pages",  default=None,   help="Page range e.g. 1-9 (default: all)")
    parser.add_argument("--output", default="mcq_style.json", help="Output JSON file")
    parser.add_argument("--append", action="store_true", help="Append to existing JSON instead of overwrite")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"ERROR: File not found: {args.pdf}")
        return

    # Parse page range
    page_range = None
    if args.pages:
        parts = args.pages.split("-")
        if len(parts) == 2:
            page_range = (int(parts[0]), int(parts[1]))
        else:
            page_range = (int(parts[0]), int(parts[0]))

    print(f"\nExtracting text from: {args.pdf}")
    if page_range:
        print(f"Pages: {page_range[0]} to {page_range[1]}")

    # Extract text
    text = extract_text_from_pdf(args.pdf, page_range)

    # Parse MCQs
    print("\nParsing MCQs...")
    mcqs = parse_mcqs(text)
    print(f"Successfully parsed: {len(mcqs)} MCQs")

    # Analyse style
    style = analyse_style(mcqs)
    print(f"\nStyle analysis:")
    print(f"  Question types: {style['question_types']}")
    print(f"  Common starters: {style['question_starters']}")

    # Load existing if appending
    existing = []
    if args.append and os.path.exists(args.output):
        with open(args.output) as f:
            data = json.load(f)
            existing = data.get("mcqs", data) if isinstance(data, dict) else data
        print(f"\nAppending to existing {len(existing)} MCQs")

    all_mcqs = existing + mcqs

    # Save output
    output_data = {
        "style":       style,
        "total":       len(all_mcqs),
        "mcqs":        all_mcqs
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved {len(all_mcqs)} MCQs to {args.output}")

    # Show 3 sample MCQs
    print("\n--- Sample MCQs extracted ---")
    for mcq in mcqs[:3]:
        print(f"\nQ{mcq['q_num']} [{mcq['type']}]: {mcq['q'][:80]}...")
        for opt in mcq["options"]:
            print(f"  {opt[:60]}")


if __name__ == "__main__":
    main()
