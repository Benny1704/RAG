from configuration.config import get_db_driver, embedding_model, db_name
from sentence_transformers import SentenceTransformer
import warnings
import json
import os

warnings.filterwarnings("ignore", message="Accessing `__path__`")

def embed_chunks(chunks: list, model: SentenceTransformer) -> list:
    print(f"Generating embeddings for {len(chunks)} chunks...")
    for chunk in chunks:
        if chunk.get("type") == "TableChunk" and chunk.get("table_markdown"):
            content_to_embed = f"{chunk.get('text', '')}\n\n{chunk.get('table_markdown')}"
        else:
            content_to_embed = chunk.get("text", "")
        chunk["embedding"] = model.encode(content_to_embed).tolist()
    return chunks


def setup_vector_index(driver):
    query = """
    CREATE VECTOR INDEX sec_chunk_index IF NOT EXISTS
    FOR (c:Chunk) ON (c.embedding)
    OPTIONS {indexConfig: {
      `vector.dimensions`: 384,
      `vector.similarity_function`: 'cosine'
    }}
    """
    with driver.session(database=db_name) as session:
        session.run(query)
        print("Verified Neo4j Vector Index 'sec_chunk_index'.")


def push_to_graph(driver, metadata: dict, chunks: list):
    print("Pushing data to Neo4j Graph...")

    params = {
        "accession":    metadata["accession_number"],
        "cik":          metadata["cik"],
        "company_name": metadata["company_name"],
        "filing_date":  metadata.get("filing_date", ""),
    }

    # Step 1: create/update the Filing node in its own query so it always commits.
    with driver.session(database=db_name) as session:
        session.run(
            """
            MERGE (f:Filing {accession_number: $accession})
            SET f.cik          = $cik,
                f.company_name = $company_name,
                f.filing_date  = $filing_date
            """,
            **params,
        ).consume()
    print(f"  Filing node created/updated: {metadata['accession_number']}")

    # Step 2: push Document → Section → Chunk hierarchy in batches.
    chunk_query = """
    MATCH (f:Filing {accession_number: $accession})
    UNWIND $chunks AS batch

    MERGE (d:Document {id: batch.document_id, accession_number: $accession})
    MERGE (f)-[:HAS_DOCUMENT]->(d)

    MERGE (s:Section {name: batch.section, document_id: batch.document_id, accession_number: $accession})
    MERGE (d)-[:HAS_SECTION]->(s)

    MERGE (c:Chunk {id: batch.chunk_id})
    SET c.type             = batch.type,
        c.text             = batch.text,
        c.table_markdown   = coalesce(batch.table_markdown, ""),
        c.image_source     = coalesce(batch.image_source, ""),
        c.section_name     = batch.section,
        c.document_id      = batch.document_id,
        c.accession_number = $accession,
        c.company_name     = $company_name,
        c.chunk_index      = batch.chunk_index,
        c.embedding        = batch.embedding

    MERGE (s)-[:CONTAINS_CHUNK]->(c)
    """

    # Process in batches of 100 to avoid large parameter payloads.
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        with driver.session(database=db_name) as session:
            session.run(chunk_query, accession=params["accession"],
                        company_name=params["company_name"], chunks=batch).consume()
        print(f"  Committed chunks {i + 1}–{min(i + batch_size, len(chunks))} of {len(chunks)}")

    # Wire sequential chunks within each Section so retrieval can expand context.
    link_query = """
    MATCH (s:Section)-[:CONTAINS_CHUNK]->(c:Chunk)
    WHERE c.accession_number = $accession
    WITH s, c ORDER BY c.document_id ASC, c.chunk_index ASC
    WITH s, collect(c) AS ordered
    UNWIND range(0, size(ordered) - 2) AS i
    WITH ordered[i] AS curr, ordered[i+1] AS nxt
    WHERE curr.document_id = nxt.document_id
    MERGE (curr)-[:NEXT_CHUNK]->(nxt)
    """
    with driver.session(database=db_name) as session:
        session.run(link_query, {"accession": metadata["accession_number"]}).consume()

    print("Successfully committed to Neo4j!")


def push_cover_info(driver, accession_number: str, cover_info: dict):
    """Create a CoverInfo node linked to the Filing node."""
    with driver.session(database=db_name) as session:
        session.run(
            """
            MATCH (f:Filing {accession_number: $accession})
            MERGE (ci:CoverInfo {accession_number: $accession})
            SET ci.registrant_name        = $registrant_name,
                ci.trading_symbol         = $trading_symbol,
                ci.exchange               = $exchange,
                ci.state_of_incorporation = $state_of_incorporation,
                ci.irs_employer_id        = $irs_employer_id,
                ci.commission_file_number = $commission_file_number
            MERGE (f)-[:HAS_COVER_INFO]->(ci)
            """,
            accession=accession_number,
            registrant_name=cover_info.get("registrant_name", ""),
            trading_symbol=cover_info.get("trading_symbol", ""),
            exchange=cover_info.get("exchange", ""),
            state_of_incorporation=cover_info.get("state_of_incorporation", ""),
            irs_employer_id=cover_info.get("irs_employer_id", ""),
            commission_file_number=cover_info.get("commission_file_number", ""),
        ).consume()
    print(f"  CoverInfo node saved (symbol={cover_info.get('trading_symbol', '—')}, exchange={cover_info.get('exchange', '—')})")


def run_ingestion(base_dir: str, cik: str, accession_number: str):
    form_dir = os.path.join(base_dir, str(cik), str(accession_number))

    metadata_path    = os.path.join(form_dir, f"{accession_number}_metadata.json")
    chunk_data_path  = os.path.join(form_dir, f"{accession_number}_chunked_data.json")
    cover_info_path  = os.path.join(form_dir, f"{accession_number}_cover_info.json")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    with open(chunk_data_path, "r") as f:
        chunks = json.load(f)
    cover_info = {}
    if os.path.exists(cover_info_path):
        with open(cover_info_path, "r") as f:
            cover_info = json.load(f)

    print(f"Loaded {len(chunks)} chunks for {metadata.get('company_name', cik)}.")

    model  = SentenceTransformer(embedding_model)
    driver = get_db_driver()

    try:
        setup_vector_index(driver)
        embedded_chunks = embed_chunks(chunks, model)
        push_to_graph(driver, metadata, embedded_chunks)
        if cover_info:
            push_cover_info(driver, accession_number, cover_info)
    finally:
        driver.close()

    print("\n=== GRAPH RAG PIPELINE COMPLETE ===")
