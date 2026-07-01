import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from workflow import step_fetch, step_already_ingested, step_download, step_chunk, step_ingest
from generation.answer import answer_question
from generation.retrieval import get_all_filings

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Form 8-K Analyst",
    page_icon="📋",
    layout="wide",
)

# ── Session state defaults ────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_filing" not in st.session_state:
    st.session_state.active_filing = None   # dict with accession_number, company_name, filing_date


# ── Sidebar — ingest a new filing ─────────────────────────────────────────────
with st.sidebar:
    st.title("Form 8-K Analyst")
    st.caption("SEC filing Q&A powered by Graph RAG")
    st.divider()

    st.subheader("Load a Filing")
    company_input = st.text_input("Company name or ticker", placeholder="e.g. Apple, TSLA")
    date_input    = st.text_input("Filing date (optional)", placeholder="YYYY-MM-DD")

    if st.button("Fetch & Ingest", type="primary", use_container_width=True):
        if not company_input.strip():
            st.error("Please enter a company name or ticker.")
        else:
            with st.status("Loading filing…", expanded=True) as status:
                try:
                    st.write("1. Querying EDGAR for the filing…")
                    state = step_fetch(company_input.strip(), date_input.strip() or None)

                    if step_already_ingested(state):
                        st.write("✅ Already in Neo4j — skipping ingestion.")
                    else:
                        st.write("2. Downloading HTML attachments…")
                        step_download(state)

                        st.write("3. Chunking documents by section…")
                        step_chunk(state)

                        st.write("4. Embedding chunks and building graph…")
                        step_ingest(state)

                    # Auto-select the newly loaded filing
                    st.session_state.active_filing = {
                        "accession_number": state["accession_number"],
                        "company_name":     state["company_name"],
                        "filing_date":      state["filing_date"],
                    }
                    st.session_state.messages = []
                    status.update(label="Filing loaded!", state="complete", expanded=False)

                except Exception as exc:
                    status.update(label="Failed", state="error", expanded=True)
                    st.error(str(exc))


# ── Main area ─────────────────────────────────────────────────────────────────
st.header("Form 8-K Analysis")

# ── Filing selector ───────────────────────────────────────────────────────────
try:
    all_filings = get_all_filings()
except Exception:
    all_filings = []

if not all_filings:
    st.info("No filings in the database yet. Use the sidebar to load one.")
    st.stop()

# Build display labels: "Company Name — YYYY-MM-DD"
def _filing_label(f: dict) -> str:
    return f"{f['company_name']}  —  {f.get('filing_date') or 'unknown date'}"

filing_labels    = [_filing_label(f) for f in all_filings]
active           = st.session_state.active_filing
default_index    = 0
if active:
    try:
        default_index = next(
            i for i, f in enumerate(all_filings)
            if f["accession_number"] == active["accession_number"]
        )
    except StopIteration:
        default_index = 0

selected_label = st.selectbox(
    "Select filing to analyse:",
    filing_labels,
    index=default_index,
    key="filing_selector",
)
selected_filing = all_filings[filing_labels.index(selected_label)]

# Reset chat when the user switches to a different filing
if (
    st.session_state.active_filing is None
    or st.session_state.active_filing["accession_number"] != selected_filing["accession_number"]
):
    st.session_state.active_filing = selected_filing
    st.session_state.messages = []

st.caption(
    f"Accession: `{selected_filing['accession_number']}`  |  "
    f"CIK: {selected_filing.get('cik', '—')}"
)
st.divider()


# ── Source renderer ───────────────────────────────────────────────────────────
def _render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)} chunks)", expanded=False):
        for i, chunk in enumerate(sources, 1):
            score_pct = round(chunk.get("score", 0) * 100, 1)
            st.markdown(
                f"**[{i}] {chunk.get('section', 'Unknown section')}** — "
                f"`{chunk.get('document_id', '')}` _(similarity: {score_pct}%)_"
            )
            if chunk.get("type") == "TableChunk" and chunk.get("table_markdown"):
                st.markdown(chunk["table_markdown"])
            else:
                txt = chunk.get("text", "")
                st.caption(txt[:400] + ("…" if len(txt) > 400 else ""))
            if i < len(sources):
                st.divider()


# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            _render_sources(msg["sources"])

# ── Question input ────────────────────────────────────────────────────────────
question = st.chat_input("Ask a question about this filing…")

if question:
    st.session_state.messages.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and generating answer…"):
            try:
                answer, sources = answer_question(
                    question=question,
                    accession_number=selected_filing["accession_number"],
                    company_name=selected_filing["company_name"],
                    top_k=2,
                )
                st.markdown(answer)
                if sources:
                    _render_sources(sources)

                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as exc:
                err = f"Error: {exc}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err, "sources": []})
