from configuration.config import get_db_driver, embedding_model, db_name
from sentence_transformers import SentenceTransformer
import re
import warnings

warnings.filterwarnings("ignore", message="Accessing `__path__`")

_model = None

# Keywords that signal a cover-page / registrant metadata question.
_COVER_KEYWORDS = re.compile(
    r'\b(registrant|trading symbol|ticker|stock symbol|exchange|listed on|'
    r'incorporated|state of incorporation|irs|employer id|commission file|'
    r'file number|exact name)\b',
    re.IGNORECASE,
)


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(embedding_model)
    return _model


def is_cover_question(question: str) -> bool:
    """Returns True if the question is asking about cover page / registrant metadata."""
    return bool(_COVER_KEYWORDS.search(question))


def get_all_filings() -> list[dict]:
    """
    Returns every Filing node in Neo4j, sorted by company then date descending.
    Each entry: {accession_number, company_name, filing_date, cik}
    """
    driver = get_db_driver()
    try:
        with driver.session(database=db_name) as session:
            result = session.run(
                """
                MATCH (f:Filing)
                RETURN f.accession_number AS accession_number,
                       f.company_name     AS company_name,
                       f.filing_date      AS filing_date,
                       f.cik              AS cik
                ORDER BY f.company_name ASC, f.filing_date DESC
                """
            )
            return [dict(r) for r in result]
    finally:
        driver.close()


def get_cover_info(accession_number: str) -> dict:
    """
    Fetch the CoverInfo node for this filing.
    Returns a dict of cover page fields, or empty dict if none saved.
    """
    driver = get_db_driver()
    try:
        with driver.session(database=db_name) as session:
            result = session.run(
                """
                MATCH (f:Filing {accession_number: $accession})-[:HAS_COVER_INFO]->(ci:CoverInfo)
                RETURN ci.registrant_name        AS registrant_name,
                       ci.trading_symbol         AS trading_symbol,
                       ci.exchange               AS exchange,
                       ci.state_of_incorporation AS state_of_incorporation,
                       ci.irs_employer_id        AS irs_employer_id,
                       ci.commission_file_number AS commission_file_number
                """,
                accession=accession_number,
            )
            row = result.single()
            return dict(row) if row else {}
    finally:
        driver.close()


def retrieve_chunks(
    question: str,
    accession_number: str,
    top_k: int = 8,
) -> list[dict]:
    """
    Vector-search the sec_chunk_index filtered to a specific filing.
    Expands each hit with its immediate neighbours for context.
    Returns a list of chunk dicts sorted by relevance score.
    """
    model = _get_model()
    embedding = model.encode(question).tolist()
    driver = get_db_driver()

    try:
        with driver.session(database=db_name) as session:
            hits = session.run(
                """
                CALL db.index.vector.queryNodes('sec_chunk_index', $top_k, $embedding)
                YIELD node AS chunk, score
                WHERE chunk.accession_number = $accession
                RETURN chunk.id             AS id,
                       chunk.text           AS text,
                       chunk.table_markdown AS table_markdown,
                       chunk.type           AS type,
                       chunk.section_name   AS section,
                       chunk.document_id    AS document_id,
                       chunk.company_name   AS company_name,
                       chunk.chunk_index    AS chunk_index,
                       score
                ORDER BY score DESC
                """,
                embedding=embedding,
                top_k=top_k,
                accession=accession_number,
            )
            results = [dict(r) for r in hits]

            if not results:
                return []

            # Expand each hit: fetch the preceding and following chunk within
            # the same document so the LLM gets surrounding context.
            hit_ids = [r["id"] for r in results]
            neighbours = session.run(
                """
                UNWIND $ids AS cid
                MATCH (c:Chunk {id: cid})
                OPTIONAL MATCH (prev)-[:NEXT_CHUNK]->(c)
                OPTIONAL MATCH (c)-[:NEXT_CHUNK]->(nxt)
                RETURN cid,
                       prev.id AS prev_id, prev.text AS prev_text,
                       prev.section_name AS prev_section,
                       nxt.id  AS next_id, nxt.text  AS next_text,
                       nxt.section_name  AS next_section
                """,
                ids=hit_ids,
            )
            context_map = {row["cid"]: dict(row) for row in neighbours}

    finally:
        driver.close()

    # Merge neighbour text into each result so callers get self-contained chunks.
    seen_ids = {r["id"] for r in results}
    for r in results:
        nb = context_map.get(r["id"], {})

        prev_text = nb.get("prev_text") or ""
        next_text = nb.get("next_text") or ""

        if prev_text and nb.get("prev_id") not in seen_ids:
            r["text"] = prev_text + " " + r["text"]
        if next_text and nb.get("next_id") not in seen_ids:
            r["text"] = r["text"] + " " + next_text

    return results


def build_context(chunks: list[dict]) -> str:
    """
    Assembles retrieved chunks into a structured string for the LLM prompt.
    Groups by section so the model sees related content together.
    """
    if not chunks:
        return "No relevant information found in the filing."

    sections: dict[str, list[str]] = {}
    for chunk in chunks:
        section = chunk.get("section") or "General"
        if section not in sections:
            sections[section] = []
        if chunk.get("type") == "TableChunk" and chunk.get("table_markdown"):
            sections[section].append(f"[Table]\n{chunk['table_markdown']}")
        elif chunk.get("type") == "ImageChunk":
            sections[section].append(f"[Image Description]\n{chunk.get('text', '')}")
        else:
            sections[section].append(chunk.get("text", ""))

    parts = []
    for section, texts in sections.items():
        parts.append(f"### {section}\n" + "\n\n".join(texts))

    return "\n\n---\n\n".join(parts)


def build_cover_context(cover: dict) -> str:
    """Formats CoverInfo fields as a structured fact block for the LLM."""
    lines = ["### Filing Cover Page"]
    field_labels = {
        "registrant_name":        "Exact name of registrant",
        "trading_symbol":         "Trading symbol",
        "exchange":               "Exchange",
        "state_of_incorporation": "State of incorporation",
        "irs_employer_id":        "IRS Employer ID",
        "commission_file_number": "Commission file number",
    }
    for key, label in field_labels.items():
        val = cover.get(key, "")
        if val:
            lines.append(f"- {label}: {val}")
    return "\n".join(lines)


def check_filing_in_graph(accession_number: str) -> bool:
    """Returns True if this filing has already been ingested into Neo4j."""
    driver = get_db_driver()
    try:
        with driver.session(database=db_name) as session:
            result = session.run(
                "MATCH (f:Filing {accession_number: $acc}) RETURN f LIMIT 1",
                acc=accession_number,
            )
            return result.single() is not None
    finally:
        driver.close()
