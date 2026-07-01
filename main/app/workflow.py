"""
Pipeline broken into individual steps so callers (e.g. Streamlit) can
report progress between phases.
"""
from extraction.form_extraction import extract_form_8k
from extraction.attachment_extraction import extract_all_attachments
from transformation.section_chunks import chunk_form_directory
from transformation.graph_creation import run_ingestion
from generation.retrieval import check_filing_in_graph

BASE_DIR = "form_data"


def step_fetch(company_name: str, filed_date: str | None) -> dict:
    """
    Phase 1 — query EDGAR and save metadata locally.
    Returns a state dict that is threaded through the remaining steps.
    """
    result = extract_form_8k(company_name, filed_date, BASE_DIR)
    if not result:
        raise ValueError(f"No Form 8-K found for '{company_name}' on {filed_date}.")
    form_8k, metadata_path = result

    accession_number = form_8k.accession_number.replace("-", "")
    return {
        "form_8k":          form_8k,
        "metadata_path":    metadata_path,
        "accession_number": accession_number,
        "cik":              form_8k.cik,
        "company_name":     form_8k.company,
        "filing_date":      str(form_8k.filing_date) if form_8k.filing_date else filed_date or "",
    }


def step_already_ingested(state: dict) -> bool:
    """Returns True if this filing is already present in Neo4j."""
    return check_filing_in_graph(state["accession_number"])


def step_download(state: dict) -> None:
    """Phase 2 — download .htm/.html attachments from EDGAR."""
    outcome = extract_all_attachments(state["form_8k"], BASE_DIR)
    if not isinstance(outcome, str) or "failed" in outcome.lower():
        raise RuntimeError(f"Attachment download failed: {outcome}")


def step_chunk(state: dict) -> None:
    """Phase 3 — parse HTML and produce section-aware chunks."""
    chunk_form_directory(BASE_DIR, state["cik"], state["accession_number"])


def step_ingest(state: dict) -> None:
    """Phase 4 — embed chunks and push the Filing→Document→Section→Chunk graph to Neo4j."""
    run_ingestion(BASE_DIR, state["cik"], state["accession_number"])


def run_pipeline(company_name: str, filed_date: str | None = None) -> dict:
    """
    Convenience wrapper: runs all steps sequentially (used by CLI / tests).
    Returns filing metadata dict with keys: cik, accession_number, company_name, filing_date.
    """
    state = step_fetch(company_name, filed_date)
    if not step_already_ingested(state):
        step_download(state)
        step_chunk(state)
        step_ingest(state)
    return {k: state[k] for k in ("cik", "accession_number", "company_name", "filing_date")}
