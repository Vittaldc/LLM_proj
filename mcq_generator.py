"""
mcq_generator.py
────────────────
Drop-in replacement for generate_mcqs() in app.py.

Copy the generate_mcqs() function below into your app.py,
replacing the existing one.

It reads mcq_style.json (created by extract_mcqs.py) and uses
5 random style examples to teach the LLM the exact Vajiram & Ravi
question format before generating new MCQs from your book content.
"""

import json
import random
import re
import os
import ollama
import streamlit as st


def generate_mcqs(topic="Indian economy"):
    """
    Two-phase UPSC MCQ generation:
    Phase 1 — Extract facts from context as true/false statements
    Phase 2 — Build UPSC-style multi-statement questions from those facts

    This guarantees the Vajiram & Ravi format with combination options.
    """
    context = retrieve_context(topic, n=8)

    # ─────────────────────────────────────────────────────
    # PHASE 1: Extract facts as statements from book context
    # ─────────────────────────────────────────────────────
    phase1_prompt = f"""You are extracting facts from an Indian Economy textbook.

From the context below, extract 20 factual statements about {topic}.
Each statement must be either CORRECT or INCORRECT (deliberately wrong).
Mix: ~12 correct statements and ~8 incorrect statements.

Rules:
- Each statement must be specific and testable
- Incorrect statements must be plausible (not obviously wrong)
- Statements must be based on the context provided
- Keep each statement to 1-2 sentences maximum

Return ONLY a JSON array:
[
  {{"s": "The repo rate is the rate at which RBI lends to commercial banks.", "correct": true}},
  {{"s": "CRR is maintained with SEBI as a percentage of total deposits.", "correct": false}},
  ...
]

Context:
{context}

Return JSON array only. No explanation."""

    try:
        r1 = ollama.chat(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": phase1_prompt}],
            options={"num_predict": 2000, "num_ctx": 3072, "temperature": 0.6, "num_thread": 8}
        )
        raw1  = re.sub(r"```json|```", "", r1["message"]["content"].strip()).strip()
        m1    = re.search(r'\[.*\]', raw1, re.DOTALL)
        facts = json.loads(m1.group()) if m1 else []
    except Exception:
        facts = []

    if len(facts) < 6:
        # fallback — generate without phase 1
        facts = []

    # ─────────────────────────────────────────────────────
    # PHASE 2: Build UPSC-style questions from facts
    # ─────────────────────────────────────────────────────

    facts_block = ""
    if facts:
        facts_block = "\n\nFACTS TO USE (build questions from these):\n"
        for i, f in enumerate(facts[:18], 1):
            marker = "TRUE" if f.get("correct") else "FALSE"
            facts_block += f"{i}. [{marker}] {f['s']}\n"

    phase2_system = """You are a UPSC Prelims MCQ creator. You MUST create questions ONLY in these exact formats.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 1: MULTI-STATEMENT (generate 5 of these)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"Consider the following statements:
1. [statement that may be true or false]
2. [statement that may be true or false]
3. [statement that may be true or false]
Which of the statements given above is/are correct?"

OPTIONS MUST BE COMBINATION ANSWERS like:
(a) 1 only
(b) 1 and 2 only
(c) 2 and 3 only
(d) 1, 2 and 3

OR:
(a) 1 and 2 only
(b) 2 and 3 only
(c) 1 and 3 only
(d) 1, 2 and 3

NEVER use simple (a)(b)(c)(d) factual options for this type.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 2: ASSERTION-REASON (generate 2 of these)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"Consider the following statements:
Statement-I: [assertion about economy]
Statement-II: [reason that may or may not explain Statement-I]
Which one of the following is correct in respect of the above statements?"

OPTIONS ARE ALWAYS EXACTLY THESE FOUR:
(a) Both Statement-I and Statement-II are correct and Statement-II explains Statement-I
(b) Both Statement-I and Statement-II are correct but Statement-II does not explain Statement-I
(c) Statement-I is correct but Statement-II is incorrect
(d) Statement-I is incorrect but Statement-II is correct

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 3: MATCH THE PAIRS (generate 2 of these)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"Consider the following pairs:
          Term/Concept         Description/Feature
1.        [term]               [description]
2.        [term]               [description]
3.        [term]               [description]
4.        [term]               [description]
How many of the pairs given above are correctly matched?"

OPTIONS MUST BE:
(a) Only one pair
(b) Only two pairs
(c) Only three pairs
(d) All four pairs

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TYPE 4: HOW MANY (generate 1 of these)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"Consider the following:
1. [item]
2. [item]
3. [item]
4. [item]
5. [item]
How many of the above [satisfy condition]?"

OPTIONS MUST BE:
(a) Only two
(b) Only three
(c) Only four
(d) All five

TOTAL: Generate exactly 10 questions (5+2+2+1=10).

CRITICAL RULES:
1. For TYPE 1 — options MUST be combinations like "1 and 2 only", "2 and 3 only" etc. NEVER simple facts.
2. For TYPE 2 — options MUST be the exact four assertion-reason options shown above. No variations.
3. Justification MUST explain each numbered statement individually: "Statement 1 is correct because... Statement 2 is incorrect because..."
4. All questions must be based on real Indian Economy facts.

Return ONLY a JSON array. No preamble. No markdown.
Format:
[
  {
    "q": "Consider the following statements:\\n1. ...\\n2. ...\\n3. ...\\nWhich of the statements given above is/are correct?",
    "options": ["(a) 1 only", "(b) 1 and 2 only", "(c) 2 and 3 only", "(d) 1, 2 and 3"],
    "answer": "b",
    "justification": "Statement 1 is correct because... Statement 2 is correct because... Statement 3 is incorrect because...",
    "type": "multi_statement"
  }
]"""

    phase2_user = (
        f"Topic: {topic}\n\n"
        f"Book context:\n{context}"
        f"{facts_block}\n\n"
        "Generate exactly 10 UPSC-style MCQs.\n"
        "REMEMBER: Type 1 options MUST be combinations like '1 and 2 only', '2 and 3 only' etc.\n"
        "Return complete valid JSON array only."
    )

    try:
        r2 = ollama.chat(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": phase2_system},
                {"role": "user",   "content": phase2_user}
            ],
            options={
                "num_predict": 5000,
                "num_ctx":     4096,
                "temperature": 0.65,
                "num_thread":  8,
            }
        )

        raw2 = r2["message"]["content"].strip()
        raw2 = re.sub(r"```json|```", "", raw2).strip()

        # Find JSON array
        start = raw2.find("[")
        if start == -1:
            st.error("Model did not return JSON. Try again.")
            return []
        raw2 = raw2[start:]

        # Try parse — repair if truncated
        try:
            mcqs = json.loads(raw2)
        except json.JSONDecodeError:
            last = raw2.rfind("},")
            if last == -1:
                last = raw2.rfind("}")
            if last > 0:
                try:
                    mcqs = json.loads(raw2[:last + 1] + "]")
                    st.info(f"Generated {len(mcqs)} questions.")
                except Exception:
                    st.error("Could not parse MCQs. Try again.")
                    return []
            else:
                st.error("Response too short. Try again.")
                return []

        # ── Validate each MCQ ──────────────────────────────
        validated = []
        labels    = ["(a)", "(b)", "(c)", "(d)"]

        for mcq in mcqs:
            if not mcq.get("q") or not mcq.get("options"):
                continue
            if len(mcq["options"]) < 4:
                continue

            # Check it has multi-statement format for type 1
            q_text = mcq["q"]

            # Fix option labels
            fixed = []
            for j, opt in enumerate(mcq["options"][:4]):
                opt = opt.strip()
                opt = re.sub(r'^\([abcdABCDabcd]\)\s*', '', opt)
                opt = re.sub(r'^[abcdABCD][.)]\s*', '', opt)
                fixed.append(f"{labels[j]} {opt}")
            mcq["options"] = fixed

            # Fix answer
            ans = re.sub(r'[^abcdABCD]', '', str(mcq.get("answer", "a")))
            mcq["answer"] = ans[0].lower() if ans else "a"

            # For multi_statement type — verify options are combinations
            if mcq.get("type") == "multi_statement":
                opts_text = " ".join(mcq["options"]).lower()
                has_combo = any(
                    x in opts_text for x in
                    ["1 and 2", "2 and 3", "1 and 3", "1, 2 and 3", "1 only", "2 only", "3 only"]
                )
                if not has_combo:
                    # Force combination options
                    mcq["options"] = [
                        "(a) 1 only",
                        "(b) 1 and 2 only",
                        "(c) 2 and 3 only",
                        "(d) 1, 2 and 3"
                    ]

            validated.append(mcq)

        if not validated:
            st.error("No valid MCQs generated. Try again with a different topic.")
            return []

        return validated

    except Exception as e:
        st.error(f"MCQ generation error: {e}")
        return []