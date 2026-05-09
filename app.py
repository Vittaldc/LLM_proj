import streamlit as st
import streamlit.components.v1 as components
import chromadb
import ollama
import sqlite3
import json
import re
import os

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CONFIG_FILE  = "./config.json"
CHROMA_PATH  = "./chroma_db"
DB_PATH      = "./quiz_scores.db"
EMBED_MODEL  = "nomic-embed-text"
MODELS       = ["gemma2:9b", "llama3:8b"]
MODEL_LABELS = {"gemma2:9b": "Gemma 2 9B", "llama3:8b": "Llama 3 8B"}

if os.path.exists(CONFIG_FILE):
    with open(CONFIG_FILE) as f:
        _cfg = json.load(f)
    DEFAULT_MODEL = _cfg.get("best_model", "gemma2:9b")
else:
    DEFAULT_MODEL = "gemma2:9b"


# ─────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            session   TEXT,
            score     INTEGER,
            total     INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    return conn


# ─────────────────────────────────────────────────────────────
# CHROMADB
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection("economy")


def retrieve_context(query, n=8):
    col    = get_chroma_collection()
    q_emb  = ollama.embed(model=EMBED_MODEL, input=query)["embeddings"][0]
    result = col.query(query_embeddings=[q_emb], n_results=n)
    chunks  = result["documents"][0]
    sources = [m["source"] for m in result["metadatas"][0]]
    context = ""
    for chunk, src in zip(chunks, sources):
        label    = "Ramesh Singh" if "economy_book" in src.lower() else "Economic Survey"
        context += f"\n[Source: {label}]\n{chunk}\n"
    return context


# ─────────────────────────────────────────────────────────────
# QUESTION TYPE DETECTION
# ─────────────────────────────────────────────────────────────
def detect_question_type(question):
    q = question.lower().strip()
    one_line_triggers = [
        "when was", "in which year", "who is", "who was",
        "what year", "what is the full form", "what does",
        "stand for", "founded in", "established in",
        "headquarters of", "current", "latest", "how many",
        "which article", "which act", "name the", "full form",
        "abbreviation", "expand", "what is the capital",
        "who heads", "who chairs",
    ]
    explain_triggers = [
        "explain", "describe", "elaborate", "discuss",
        "what is the impact", "how does", "why does",
        "what are the effects", "differentiate", "compare",
        "what are the causes", "critically analyse",
        "analyse", "evaluate", "justify", "illustrate",
    ]
    for t in one_line_triggers:
        if t in q: return "factual"
    for t in explain_triggers:
        if t in q: return "explanation"
    return "explanation"


# ─────────────────────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────────────────────
def score_factual(question, answer):
    score  = 0
    length = len(answer)
    if 20 < length < 150:    score += 40
    elif length < 250:        score += 25
    elif length > 500:        score -= 20
    stopwords = {"what","is","the","a","an","of","in","when","who","which","how","many","was","were","are"}
    key_terms = set(question.lower().split()) - stopwords
    score    += min(sum(1 for t in key_terms if t in answer.lower()) * 10, 30)
    if re.search(r'\b\d{4}\b', answer):   score += 20
    elif re.search(r'\b\d+\b', answer):   score += 10
    filler = ["certainly","of course","great question","sure","absolutely","definitely"]
    if not any(f in answer.lower() for f in filler): score += 10
    return max(0, min(score, 100))


def score_explanation(question, answer):
    score  = 0
    length = len(answer)
    if length > 800:    score += 25
    elif length > 400:  score += 15
    elif length > 200:  score += 8
    elif length < 100:  score -= 10
    if "\n" in answer:            score += 10
    if answer.count("\n") > 3:    score += 5
    stopwords = {"what","is","the","a","an","of","in","and","to","how","why","does","are","explain","define","tell","me","describe"}
    key_terms = set(question.lower().split()) - stopwords
    score    += min(sum(1 for t in key_terms if t in answer.lower()) * 5, 20)
    if any(ind in answer.lower() for ind in ["for example","e.g","%","crore","lakh","rs.","₹"]): score += 15
    score    += min(sum(1 for d in ["rbi","gdp","fiscal","monetary","inflation","deficit","surplus","policy","india","economy"] if d in answer.lower()) * 2, 15)
    words = answer.lower().split()
    if len(set(words)) / max(len(words), 1) < 0.4: score -= 10
    return max(0, min(score, 100))


def score_response(question, answer):
    return score_factual(question, answer) if detect_question_type(question) == "factual" else score_explanation(question, answer)


# ─────────────────────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────────────────────
def build_messages(history, question, context):
    system = """You are an expert teacher on the Indian Economy, trained on
Ramesh Singh's Indian Economy book and the Economic Survey of India.

CRITICAL — match your answer length to the question type:
- Factual questions (year, name, full form, who, when, how many):
  Answer in 1-2 sentences only. Be direct. No padding.
- Explanation questions (explain, describe, discuss, analyse, compare):
  Give a detailed structured answer with examples and data.

Rules:
- Answer conversationally and remember chat history
- Mention source (Ramesh Singh or Economic Survey) when relevant
- Never pad short answers. Never give one-line answers to explanation questions."""

    messages = [{"role": "system", "content": system}]
    for msg in history[-12:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({
        "role": "user",
        "content": f"Context from books:\n{context}\n\nQuestion: {question}"
    })
    return messages


# ─────────────────────────────────────────────────────────────
# STREAM MODEL
# ─────────────────────────────────────────────────────────────
def stream_model(model, messages, placeholder):
    full = ""
    try:
        stream = ollama.chat(
            model=model, messages=messages, stream=True,
            options={"num_predict": 512, "num_ctx": 2048, "temperature": 0.7, "num_thread": 8}
        )
        for chunk in stream:
            full += chunk["message"]["content"]
            placeholder.markdown(full + "▌")
    except Exception:
        if not full:
            full = "⚠️ Response timed out. Try again or switch to single model mode."
    placeholder.markdown(full)
    return full


# ─────────────────────────────────────────────────────────────
# MCQ GENERATION
# ─────────────────────────────────────────────────────────────
# def generate_mcqs(topic="Indian economy"):
#     context = retrieve_context(topic, n=12)
#     system  = """MCQ creator for Indian Economy (UPSC). Generate exactly 18 MCQs.
# Return ONLY a JSON array. No preamble, no markdown backticks.
# Each item: {"q":"...","options":["A)...","B)...","C)...","D)..."],"answer":"A","justification":"..."}"""
#     response = ollama.chat(
#         model=DEFAULT_MODEL,
#         messages=[
#             {"role": "system", "content": system},
#             {"role": "user", "content": f"Context:\n{context}\n\nGenerate 18 MCQs as JSON array."}
#         ],
#         options={"num_predict": 3000, "num_ctx": 3072, "temperature": 0.7}
#     )
#     raw   = re.sub(r"```json|```", "", response["message"]["content"].strip()).strip()
#     match = re.search(r'\[.*\]', raw, re.DOTALL)
#     if match:
#         try:    return json.loads(match.group())
#         except: st.error("Could not parse MCQs."); return []
#     return []

def generate_mcqs(topic="Indian economy"):
    context = retrieve_context(topic, n=10)

    # Load style examples from Vajiram & Ravi paper
    style_block = ""
    if os.path.exists("mcq_style.json"):
        with open("mcq_style.json", encoding="utf-8") as f:
            data = json.load(f)
        all_mcqs = data.get("mcqs", [])
        if all_mcqs:
            import random
            samples = random.sample(all_mcqs, min(6, len(all_mcqs)))
            style_block = "\n\nSTYLE REFERENCE — Match this exact exam format:\n\n"
            for i, ex in enumerate(samples, 1):
                style_block += f"Example {i} [{ex.get('type','general')}]:\n"
                style_block += f"Q: {ex['q']}\n"
                for opt in ex.get("options", []):
                    style_block += f"  {opt}\n"
                style_block += "\n"

    system = (
        "You are an MCQ creator for Indian Economy (UPSC Prelims).\n"
        + style_block
        + "\nGenerate exactly 18 MCQs from the book context in the EXACT style above.\n"
        "Use formats like:\n"
        "- 'Consider the following statements: 1... 2... Which is/are correct?'\n"
        "- 'Statement-I: ... Statement-II: ... Which is correct?'\n"
        "- 'Consider the following pairs: ... How many are correctly matched?'\n"
        "- 'How many of the above are...'\n\n"
        "Return ONLY a JSON array. No preamble, no markdown backticks.\n"
        'Each item: {"q":"...","options":["(a)...","(b)...","(c)...","(d)..."],"answer":"a","justification":"..."}'
    )

    try:
        resp = ollama.chat(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": f"Book context:\n{context}\n\nGenerate 18 MCQs as a JSON array only."}
            ],
            options={"num_predict": 3000, "num_ctx": 3072, "temperature": 0.75}
        )
        raw   = re.sub(r"```json|```", "", resp["message"]["content"].strip()).strip()
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        else:
            st.error("MCQ generation failed — model did not return valid JSON. Try again.")
            return []
    except Exception as e:
        st.error(f"MCQ generation error: {e}")
        return []


# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Indian Economy Bot",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# INJECT JS via components.html — this runs in parent frame
# This is the ONLY reliable way to run JS in Streamlit
# ─────────────────────────────────────────────────────────────
components.html("""
<script>
(function() {
    // Walk up from this iframe to find the Streamlit parent document
    function getParentDoc() {
        try { return window.parent.document; }
        catch(e) { return null; }
    }

    function pin() {
        const doc = getParentDoc();
        if (!doc) return;

        // Try both selector names Streamlit uses across versions
        const el = doc.querySelector('[data-testid="stBottom"]')
                || doc.querySelector('[data-testid="stChatInputContainer"]');

        if (!el) { setTimeout(pin, 300); return; }

        // Already pinned
        if (el.getAttribute('data-pinned') === 'true') return;

        // Apply fixed positioning directly on the element
        el.style.cssText = [
            'position: fixed',
            'bottom: 0',
            'left: 0',
            'right: 0',
            'width: 100%',
            'z-index: 999999',
            'background-color: #0e1117',
            'border-top: 1px solid #333',
            'padding: 10px 2rem 14px',
            'box-sizing: border-box'
        ].join(' !important; ') + ' !important';

        el.setAttribute('data-pinned', 'true');

        // Add bottom padding to main content so it doesn't hide behind bar
        const main = doc.querySelector('.main .block-container')
                  || doc.querySelector('section.main > div');
        if (main) {
            main.style.paddingBottom = '100px';
        }

        // Style the textarea
        const ta = el.querySelector('textarea');
        if (ta) {
            ta.style.cssText = [
                'border-radius: 12px',
                'border: 1.5px solid #444',
                'background-color: #1e1e2e',
                'color: #f0f0f0',
                'font-size: 0.95rem',
                'padding: 12px 16px',
                'resize: none'
            ].join(' !important; ') + ' !important';
        }
    }

    // Run immediately and keep retrying
    pin();
    setInterval(pin, 500);

    // Also watch for DOM changes (Streamlit re-renders)
    const doc = getParentDoc();
    if (doc) {
        new MutationObserver(pin).observe(doc.body, {
            childList: true, subtree: true
        });
    }
})();
</script>
""", height=0)

# ─────────────────────────────────────────────────────────────
# BOTTOM PADDING via st.markdown (belt + suspenders)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
.main .block-container { padding-bottom: 100px !important; }
section.main > div     { padding-bottom: 100px !important; }
[data-testid="stChatInput"] textarea {
    border-radius: 12px !important;
    border: 1.5px solid #444 !important;
    background-color: #1e1e2e !important;
    color: #f0f0f0 !important;
    font-size: 0.95rem !important;
    padding: 12px 16px !important;
    resize: none !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.18) !important;
    outline: none !important;
}
</style>
""", unsafe_allow_html=True)

conn = init_db()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("🇮🇳 Economy Bot")
    st.caption("Ramesh Singh + Economic Survey · 100% Local")
    st.markdown("---")

    st.markdown("**Answer mode:**")
    show_both = st.toggle("Dual model (both answer)", value=True)
    if show_both:
        st.caption("Both Gemma 2 + Llama 3 answer. Best score wins.")
    else:
        st.caption(f"Only {MODEL_LABELS[DEFAULT_MODEL]} answers. Faster + cooler.")

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("- Factual questions → short direct answer scored")
    st.markdown("- Explanation questions → detailed answer scored")
    st.markdown("- Auto-scorer picks the better model response")
    st.markdown("---")

    if st.button("🗑️ Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.caption(f"Default model: `{DEFAULT_MODEL}`")
    st.caption(f"Embed model: `{EMBED_MODEL}`")


# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📝 MCQ Quiz", "📊 My Scores"])


# ═════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ═════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Chat with your Economy Books")
    st.caption("Factual questions get short answers · Explanation questions get detailed answers · Best model wins")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": (
                "👋 Hello! I'm your Indian Economy study assistant trained on "
                "**Ramesh Singh's Indian Economy** and the **Economic Survey of India**.\n\n"
                "I automatically detect your question type:\n"
                "- **Factual questions** (year, name, full form) → short direct answer\n"
                "- **Explanation questions** (explain, discuss, analyse) → detailed answer\n\n"
                "For every question I run both **Gemma 2 9B** and **Llama 3 8B** and "
                "give you the better answer automatically. Ask me anything!"
            )
        })

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask anything about Indian Economy..."):

        q_type = detect_question_type(prompt)

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            if q_type == "factual":
                st.caption("🎯 Detected: factual question → expecting short direct answer")
            else:
                st.caption("📖 Detected: explanation question → expecting detailed answer")

        with st.spinner("Retrieving relevant content from books..."):
            context = retrieve_context(prompt)

        history_before = st.session_state.chat_history[:-1]
        messages       = build_messages(history_before, prompt, context)
        responses = {}
        scores    = {}

        if show_both:
            for model in MODELS:
                with st.chat_message("assistant"):
                    st.caption(f"🤖 **{MODEL_LABELS[model]}** is answering...")
                    placeholder = st.empty()
                    response    = stream_model(model, messages, placeholder)
                    responses[model] = response
                    scores[model]    = score_response(prompt, response)
                    st.caption(
                        f"Score: `{scores[model]}/100`  "
                        f"({'brevity rewarded' if q_type == 'factual' else 'detail rewarded'})"
                    )

            winner       = max(scores, key=scores.get)
            loser        = [m for m in MODELS if m != winner][0]
            winner_label = MODEL_LABELS[winner]
            winner_resp  = responses[winner]

            with st.chat_message("assistant"):
                st.success(
                    f"🏆 **Best answer: {winner_label}** "
                    f"(scored {scores[winner]}/100 vs {scores[loser]}/100 for {MODEL_LABELS[loser]})"
                )
                st.markdown(winner_resp)
                with st.expander("📚 View source chunks retrieved from books"):
                    st.text(context)
        else:
            with st.chat_message("assistant"):
                st.caption(f"🤖 **{MODEL_LABELS[DEFAULT_MODEL]}** is answering...")
                placeholder  = st.empty()
                winner_resp  = stream_model(DEFAULT_MODEL, messages, placeholder)
                single_score = score_response(prompt, winner_resp)
                winner_label = MODEL_LABELS[DEFAULT_MODEL]
                st.caption(
                    f"Score: `{single_score}/100`  "
                    f"({'brevity rewarded' if q_type == 'factual' else 'detail rewarded'})"
                )
                with st.expander("📚 View source chunks retrieved from books"):
                    st.text(context)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": f"*(Best answer from {winner_label})*\n\n{winner_resp}"
        })


# ═════════════════════════════════════════════════════════════
# TAB 2 — MCQ QUIZ
# ═════════════════════════════════════════════════════════════
with tab2:
    st.subheader("MCQ Quiz — 18 Questions")
    st.markdown("*Every quiz generates fresh questions. Topic is optional.*")

    col1, col2 = st.columns([3, 1])
    with col1:
        topic_input = st.text_input(
            "Topic (optional):",
            placeholder="e.g. monetary policy, balance of payments, inflation, NITI Aayog"
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        generate_btn = st.button("Generate Quiz 🎯", type="primary")

    if generate_btn:
        topic = topic_input.strip() if topic_input.strip() else "Indian economy concepts"
        with st.spinner(f"Generating 18 questions on '{topic}'..."):
            mcqs = generate_mcqs(topic)
        if mcqs:
            st.session_state.mcqs       = mcqs
            st.session_state.answers    = {}
            st.session_state.submitted  = False
            st.session_state.quiz_topic = topic
            st.success(f"✅ {len(mcqs)} questions generated on '{topic}'!")
        else:
            st.error("Failed to generate MCQs. Please try again.")

    if "mcqs" in st.session_state and st.session_state.mcqs:
        mcqs = st.session_state.mcqs
        st.markdown("---")
        st.markdown(f"**Topic: {st.session_state.get('quiz_topic', 'General')}**")

        for i, q in enumerate(mcqs):
            st.markdown(f"**Q{i+1}. {q['q']}**")
            choice = st.radio(
                f"q{i}", q["options"],
                key=f"q_{i}", index=None, label_visibility="collapsed"
            )
            if choice:
                st.session_state.answers[i] = choice[0]
            st.markdown("")

        st.markdown("---")
        answered = len(st.session_state.answers)
        st.caption(f"Answered: {answered} / {len(mcqs)}")

        if st.button("Submit Quiz ✅", type="primary"):
            st.session_state.submitted = True
            score = sum(
                1 for i, q in enumerate(mcqs)
                if st.session_state.answers.get(i, "") == q["answer"]
            )
            st.session_state.score = score
            conn.execute(
                "INSERT INTO scores (session, score, total) VALUES (?, ?, ?)",
                (st.session_state.get("quiz_topic", "general"), score, len(mcqs))
            )
            conn.commit()

        if st.session_state.get("submitted"):
            score = st.session_state.score
            total = len(mcqs)
            pct   = round(score / total * 100)
            if pct >= 80:
                st.success(f"### 🏆 Score: {score} / {total} ({pct}%) — Excellent!")
            elif pct >= 60:
                st.warning(f"### 👍 Score: {score} / {total} ({pct}%) — Good, keep revising!")
            else:
                st.error(f"### 📖 Score: {score} / {total} ({pct}%) — Need more practice!")

            st.markdown("---")
            st.markdown("### Answer Key with Justifications")
            for i, q in enumerate(mcqs):
                user_ans = st.session_state.answers.get(i, "Not answered")
                correct  = q["answer"]
                if user_ans == correct:
                    st.success(f"✅ Q{i+1}: Your answer **{user_ans}** is correct!")
                else:
                    st.error(f"❌ Q{i+1}: You answered **{user_ans}** — Correct answer is **{correct}**")
                st.info(f"**Justification:** {q['justification']}")
                st.markdown("")


# ═════════════════════════════════════════════════════════════
# TAB 3 — SCORES
# ═════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📊 Your Quiz History")
    rows = conn.execute(
        "SELECT session, score, total, timestamp FROM scores ORDER BY timestamp DESC LIMIT 30"
    ).fetchall()

    if rows:
        total_attempts = len(rows)
        avg_pct        = round(sum(r[1]/r[2]*100 for r in rows) / total_attempts)
        best           = max(rows, key=lambda r: r[1]/r[2])

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Attempts", total_attempts)
        m2.metric("Average Score",  f"{avg_pct}%")
        m3.metric("Best Score",     f"{round(best[1]/best[2]*100)}%  ({best[0]})")

        st.markdown("---")
        for r in rows:
            pct = round(r[1]/r[2]*100)
            bar = "🟩" * (pct//10) + "⬜" * (10 - pct//10)
            st.markdown(f"{bar} **{pct}%** — {r[1]}/{r[2]} — `{r[0]}` — *{r[3]}*")
    else:
        st.info("No quiz attempts yet. Go to the MCQ Quiz tab to start!")
