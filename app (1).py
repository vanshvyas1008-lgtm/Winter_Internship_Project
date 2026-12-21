"""
ScholarLens AI — PDF Research Assistant
Run: python -m streamlit run app.py --server.port 8502
Features:
- Upload and analyze multiple PDFs
- Extractive document summaries
- Retrieval-based Q&A with page references
- Automatic study quiz generation
- Optional built-in sample knowledge from sample_documents.csv

This app uses local, extractive NLP (TF-IDF). It does not send documents to an external AI service.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


APP_DIR = Path(__file__).resolve().parent
DATASET_PATH = APP_DIR / "sample_documents.csv"

st.set_page_config(
    page_title="ScholarLens AI | Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling --------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #0b1020; color: #edf2ff; }
    [data-testid="stSidebar"] { background: #111a2e; border-right: 1px solid #263451; }
    .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #172b50, #18213b 58%, #25204b);
        border: 1px solid #35476c; margin-bottom: 1.2rem;
    }
    .hero h1 { font-family: 'Space Grotesk', sans-serif; margin: 0; color: #fff; }
    .hero p { color: #bdc9e4; margin: .45rem 0 0; }
    .metric-card {
        background: #131e34; border: 1px solid #2a3b5c;
        border-radius: 14px; padding: 1rem 1.1rem;
    }
    .metric-label { color: #9eafd0; font-size: .85rem; }
    .metric-value { color: #fff; font-size: 1.65rem; font-weight: 700; }
    .source-card {
        background: #131e34; border: 1px solid #2a3b5c;
        border-left: 4px solid #6c8cff; border-radius: 10px;
        padding: .85rem 1rem; margin: .55rem 0;
    }
    .muted { color: #a8b6d2; font-size: .9rem; }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #526ff5, #8b5cf6);
        border: 0; border-radius: 10px; font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Text helpers ---------------------------------
def clean_text(text: str) -> str:
    """Normalize whitespace while preserving sentence boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", clean_text(text))
    return [p.strip() for p in parts if len(p.strip()) > 35]


def chunk_text(text: str, max_words: int = 180, overlap: int = 35) -> List[str]:
    words = clean_text(text).split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_pdf(uploaded_file) -> List[Dict]:
    """Return one record per non-empty PDF page."""
    records = []
    try:
        reader = PdfReader(uploaded_file)
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = clean_text(page.extract_text() or "")
            if page_text:
                records.append(
                    {
                        "document": uploaded_file.name,
                        "page": page_number,
                        "text": page_text,
                        "origin": "PDF",
                    }
                )
    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
    return records


def load_sample_records() -> List[Dict]:
    """Load the included CSV dataset, if present."""
    if not DATASET_PATH.exists():
        return []
    try:
        df = pd.read_csv(DATASET_PATH).fillna("")
        needed = {"title", "category", "content"}
        if not needed.issubset(df.columns):
            return []
        return [
            {
                "document": str(row["title"]),
                "page": int(row.get("page", 1) or 1),
                "text": clean_text(str(row["content"])),
                "origin": "Sample dataset",
                "category": str(row["category"]),
            }
            for _, row in df.iterrows()
            if str(row["content"]).strip()
        ]
    except Exception:
        return []


def build_chunks(records: List[Dict]) -> List[Dict]:
    result = []
    for record in records:
        for part_no, part in enumerate(chunk_text(record["text"]), start=1):
            result.append(
                {
                    **record,
                    "text": part,
                    "chunk": part_no,
                }
            )
    return result


def retrieve(question: str, chunks: List[Dict], top_k: int = 4) -> List[Tuple[float, Dict]]:
    if not question.strip() or not chunks:
        return []
    corpus = [item["text"] for item in chunks]
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus + [question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        ranked = scores.argsort()[::-1][:top_k]
        return [(float(scores[i]), chunks[int(i)]) for i in ranked if scores[i] > 0]
    except ValueError:
        return []


def summarize_text(text: str, sentence_count: int = 5) -> str:
    """Simple extractive summary using TF-IDF sentence importance."""
    sentences = split_sentences(text)
    if not sentences:
        return clean_text(text)[:900] or "No readable text was found."
    if len(sentences) <= sentence_count:
        return " ".join(sentences)
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(sentences)
        importance = matrix.sum(axis=1).A1
        selected = sorted(importance.argsort()[-sentence_count:])
        return " ".join(sentences[i] for i in selected)
    except ValueError:
        return " ".join(sentences[:sentence_count])


def make_quiz(text: str, count: int = 5) -> List[Dict]:
    """Create simple fill-in-the-blank questions from informative sentences."""
    sentences = split_sentences(text)
    candidates = []
    stop = {
        "which", "their", "there", "these", "those", "about", "because",
        "through", "between", "where", "while", "being", "would", "could",
        "should", "after", "before", "under", "over", "using", "based",
    }
    for sentence in sentences:
        words = re.findall(r"\b[A-Za-z][A-Za-z-]{4,}\b", sentence)
        useful = [w for w in words if w.lower() not in stop]
        if len(useful) < 3:
            continue
        answer = max(useful, key=len)
        blanked = re.sub(r"\b" + re.escape(answer) + r"\b", "________", sentence, count=1)
        if blanked != sentence:
            candidates.append({"question": blanked, "answer": answer, "source": sentence})
    # De-duplicate while preserving order
    seen, unique = set(), []
    for item in candidates:
        key = item["question"]
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:count]


def metric(label: str, value: str):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


# ----------------------------- Session state --------------------------------
if "records" not in st.session_state:
    st.session_state.records = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "processed_signature" not in st.session_state:
    st.session_state.processed_signature = None

# -------------------------------- Sidebar ------------------------------------
with st.sidebar:
    st.markdown("## 📚 ScholarLens AI")
    st.caption("Your local research and study companion")
    page = st.radio(
        "Workspace",
        ["Overview", "Ask documents", "Summarize", "Study quiz"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("### 1. Add your documents")
    uploads = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload more than one PDF.",
    )
    use_sample = st.checkbox("Include built-in sample dataset", value=True)
    if st.button("Process documents", type="primary", use_container_width=True):
        new_records = []
        if use_sample:
            new_records.extend(load_sample_records())
        if uploads:
            progress = st.progress(0, text="Reading PDFs...")
            for i, uploaded in enumerate(uploads):
                new_records.extend(extract_pdf(uploaded))
                progress.progress((i + 1) / len(uploads), text=f"Read {uploaded.name}")
            progress.empty()
        st.session_state.records = new_records
        st.session_state.chunks = build_chunks(new_records)
        st.session_state.processed_signature = (
            tuple((u.name, u.size) for u in uploads) if uploads else tuple()
        )
        if new_records:
            st.success(f"Processed {len(new_records)} pages/records.")
        else:
            st.warning("No readable content found. Upload a text-based PDF or enable the sample dataset.")
    st.caption("PDFs are processed locally in this app session.")

# --------------------------------- Header ------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>ScholarLens AI</h1>
      <p>Turn lengthy research PDFs into searchable knowledge, concise summaries, and study questions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

records = st.session_state.records
chunks = st.session_state.chunks
doc_names = sorted({r["document"] for r in records})
all_text = "\n".join(r["text"] for r in records)

if page == "Overview":
    st.subheader("Research workspace")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric("Documents", str(len(doc_names)))
    with c2:
        metric("Pages / records", str(len(records)))
    with c3:
        metric("Searchable chunks", str(len(chunks)))

    st.write("")
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("### Welcome to your research desk")
        st.write(
            "Upload one or more PDFs in the sidebar, then process them. "
            "Ask questions across the collection, generate concise summaries, "
            "or create a quick revision quiz."
        )
        st.markdown("**Suggested workflow**")
        st.markdown(
            "1. Upload your lecture notes or research papers.\n"
            "2. Select **Process documents**.\n"
            "3. Open **Ask documents** and ask a focused question.\n"
            "4. Check the cited document and page before using an answer."
        )
    with right:
        st.markdown("### Included capabilities")
        st.markdown(
            "- 🔎 Search across multiple PDFs\n"
            "- 📌 Answers with source and page references\n"
            "- 📝 Extractive summaries\n"
            "- 🎯 Automatic fill-in-the-blank quiz\n"
            "- 📊 Document collection overview"
        )
    if doc_names:
        st.markdown("### Loaded documents")
        st.dataframe(
            pd.DataFrame({"Document": doc_names}),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No documents processed yet. Use the sidebar to upload PDFs or load the sample dataset.")

elif page == "Ask documents":
    st.subheader("Ask your research collection")
    st.caption("Answers are assembled from the most relevant passages. Always verify the source passage.")
    if not chunks:
        st.info("Process at least one PDF or the sample dataset from the sidebar first.")
    else:
        question = st.text_area(
            "Your question",
            placeholder="Example: What are the main benefits of renewable energy?",
            height=100,
        )
        top_k = st.slider("Number of source passages", 1, 8, 4)
        if st.button("Find answer", type="primary"):
            results = retrieve(question, chunks, top_k=top_k)
            if not results:
                st.warning("I couldn't find a strong matching passage. Try different keywords or a more specific question.")
            else:
                st.markdown("### Evidence-based response")
                best_score = results[0][0]
                if best_score < 0.05:
                    st.warning("The match is weak. Treat the passages below as possible leads, not a reliable answer.")
                answer_text = " ".join(item["text"] for score, item in results[:3])
                st.write(summarize_text(answer_text, sentence_count=4))
                st.markdown("### Supporting passages")
                for score, item in results:
                    st.markdown(
                        f'<div class="source-card"><b>{item["document"]}</b> '
                        f'<span class="muted">· Page {item["page"]} · Match {score:.2f}</span><br>'
                        f'{item["text"]}</div>',
                        unsafe_allow_html=True,
                    )

elif page == "Summarize":
    st.subheader("Document summarizer")
    if not records:
        st.info("Process documents from the sidebar to create summaries.")
    else:
        selected = st.selectbox("Choose a document", doc_names)
        selected_text = "\n".join(r["text"] for r in records if r["document"] == selected)
        length = st.select_slider("Summary length", options=["Short", "Medium", "Detailed"], value="Medium")
        sentence_count = {"Short": 3, "Medium": 5, "Detailed": 8}[length]
        if st.button("Generate summary", type="primary"):
            summary = summarize_text(selected_text, sentence_count=sentence_count)
            st.markdown("### Summary")
            st.write(summary)
            st.download_button(
                "Download summary (.txt)",
                data=summary,
                file_name=f"{Path(selected).stem}_summary.txt",
                mime="text/plain",
            )
        with st.expander("View extracted document text"):
            st.write(selected_text[:12000] + ("…" if len(selected_text) > 12000 else ""))

elif page == "Study quiz":
    st.subheader("Revision quiz generator")
    if not records:
        st.info("Process documents from the sidebar to generate a quiz.")
    else:
        selected = st.selectbox("Quiz source document", doc_names)
        selected_text = "\n".join(r["text"] for r in records if r["document"] == selected)
        number = st.slider("Number of questions", 3, 10, 5)
        quiz = make_quiz(selected_text, count=number)
        if not quiz:
            st.warning("Not enough extractable sentences were found. Try a text-based PDF with complete sentences.")
        else:
            st.caption(f"{len(quiz)} questions generated from {selected}.")
            for i, item in enumerate(quiz, start=1):
                with st.container(border=True):
                    st.markdown(f"**Q{i}. {item['question']}**")
                    with st.expander("Reveal answer"):
                        st.success(item["answer"])
                        st.caption(f"Source sentence: {item['source']}")

st.divider()
st.caption(
    "ScholarLens AI uses local TF-IDF retrieval and extractive text processing. "
    "It is a study aid, not a substitute for reading and verifying original sources."
)
