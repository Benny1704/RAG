from unstructured.partition.html import partition_html
from transformation.image_processing import extract_and_describe_images
from configuration.config import extensions
from io import StringIO
import pandas as pd
import json
import re
import os


def extract_cover_info(elements: list) -> dict:
    """
    Scan the first elements of a Form 8-K for structured cover page fields.
    Returns a dict; empty string for any field that couldn't be found.
    """
    info = {
        "registrant_name":        "",
        "trading_symbol":         "",
        "exchange":               "",
        "state_of_incorporation": "",
        "irs_employer_id":        "",
        "commission_file_number": "",
    }

    texts = [str(el.text).strip() for el in elements[:60] if str(el.text).strip()]
    full_text = " ".join(texts)

    m = re.search(r'([A-Z]{1,5})\s*\(Trading Symbol', full_text, re.IGNORECASE)
    if m:
        info["trading_symbol"] = m.group(1).strip()

    m = re.search(
        r'(NYSE(?:\s+\w+)*|Nasdaq(?:\s+\w+)*|AMEX|CBOE|OTC(?:\s+\w+)*)',
        full_text, re.IGNORECASE
    )
    if m:
        info["exchange"] = m.group(1).strip()

    m = re.search(r'([^\n.]{3,80}?)\s*\(Exact name of registrant', full_text, re.IGNORECASE)
    if m:
        info["registrant_name"] = m.group(1).strip()

    m = re.search(r'([A-Za-z ]{3,30}?)\s*\(State or other jurisdiction', full_text, re.IGNORECASE)
    if m:
        info["state_of_incorporation"] = m.group(1).strip()

    m = re.search(r'\b(\d{2}-\d{7})\b', full_text)
    if m:
        info["irs_employer_id"] = m.group(1)

    m = re.search(r'\b(\d{1,3}-\d{4,6})\b', full_text)
    if m:
        info["commission_file_number"] = m.group(1)

    return info


def process_html_file_deterministically(file_path: str, document_id: str, elements=None) -> list:
    print(f"  -> Parsing {os.path.basename(file_path)}...")

    if elements is None:
        elements = partition_html(filename=file_path)
    
    extracted_nodes = []
    current_section = "Header and Metadata" # Default starting section
    text_buffer = []
    chunk_counter = 0
    
    def flush_text_buffer():
        """Helper function: Takes accumulated text, packages it into a Node, and clears the buffer."""
        nonlocal text_buffer, chunk_counter, current_section, extracted_nodes, document_id
        if not text_buffer:
            return
            
        combined_text = " ".join(text_buffer)
        clean_text = " ".join(combined_text.split()) # Remove \n and \t
        
        if len(clean_text) >= 15:
            extracted_nodes.append({
                "chunk_id":    f"{document_id}_chunk_{chunk_counter}",
                "chunk_index": chunk_counter,
                "document_id": document_id,
                "section":     current_section,
                "type":        "TextChunk",
                "text":        clean_text,
                "table_markdown": None
            })
            chunk_counter += 1
            
        text_buffer.clear()

    # 2. Iterate through the document line-by-line
    for el in elements:
        raw_text = str(el.text).strip()
        if not raw_text:
            continue
            
        # --- A. CHECK FOR SECTION BOUNDARIES ---
        # If we hit an SEC Item, "SIGNATURES", or an Exhibit header, we cut the chunk immediately.
        if re.match(r"^(Item\s+\d{1,2}\.\d{2}|SIGNATURES|EXHIBIT\s+\d{1,2}\.\d{1,2})", raw_text, re.IGNORECASE):
            flush_text_buffer()           # Save everything we read previously
            current_section = raw_text    # Update our active folder (e.g., "Item 2.02")
            continue                      # Move to the next line
            
        # --- B. CHECK FOR FINANCIAL TABLES ---
        if type(el).__name__ == "Table":
            flush_text_buffer() # Save any narrative text leading up to the table
            
            raw_html = getattr(el.metadata, "text_as_html", None)
            table_markdown = None
            
            if raw_html:
                try:
                    df = pd.read_html(StringIO(raw_html))[0]
                    df.dropna(how="all", inplace=True)
                    df.dropna(axis=1, how="all", inplace=True)
                    table_markdown = df.to_markdown(index=False)
                except Exception:
                    pass
            
            if table_markdown:
                clean_text = " ".join(raw_text.split())
                extracted_nodes.append({
                    "chunk_id":    f"{document_id}_chunk_{chunk_counter}",
                    "chunk_index": chunk_counter,
                    "document_id": document_id,
                    "section":     current_section,
                    "type":        "TableChunk",
                    "text":        clean_text,
                    "table_markdown": table_markdown
                })
                chunk_counter += 1
            else:
                # If the table was just empty formatting, treat it as normal text
                text_buffer.append(raw_text)
                
        # --- C. NORMAL NARRATIVE TEXT ---
        else:
            text_buffer.append(raw_text)
            
            # Prevent standard text chunks from getting too massive for the Vector DB
            if sum(len(t) for t in text_buffer) > 2000:
                flush_text_buffer()

    # 3. Flush whatever is left at the very end of the document
    flush_text_buffer()
    
    return extracted_nodes


def chunk_form_directory(base_dir: str, cik: str, accession_number: str):
    form_dir = os.path.join(base_dir, str(cik), str(accession_number))
    all_document_chunks = []
    cover_info = {}

    # Load base_url from saved metadata so image URLs can be resolved.
    metadata_path = os.path.join(form_dir, f"{accession_number}_metadata.json")
    base_url = ""
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            base_url = json.load(f).get("base_url", "")

    print(f"Starting deterministic chunking process for CIK: {cik} | Accession: {accession_number}")

    for file_name in sorted(os.listdir(form_dir)):
        if file_name.lower().endswith(extensions):
            file_path = os.path.join(form_dir, file_name)
            document_id = file_name.rsplit('.', 1)[0]

            elements = partition_html(filename=file_path)
            document_chunks = process_html_file_deterministically(file_path, document_id, elements=elements)
            all_document_chunks.extend(document_chunks)

            # Extract cover info from the first file only (main 8-K body).
            if not cover_info:
                extracted = extract_cover_info(elements)
                if any(extracted.values()):
                    cover_info = extracted

            # Describe any images found in this file and add as ImageChunks.
            if base_url:
                image_chunks = extract_and_describe_images(
                    file_path, document_id, base_url,
                    chunk_start_index=len(all_document_chunks),
                )
                if image_chunks:
                    all_document_chunks.extend(image_chunks)
                    print(f"  Added {len(image_chunks)} image chunk(s) from {file_name}")

    output_path = os.path.join(form_dir, f"{accession_number}_chunked_data.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_document_chunks, f, indent=4)

    cover_path = os.path.join(form_dir, f"{accession_number}_cover_info.json")
    with open(cover_path, "w", encoding="utf-8") as f:
        json.dump(cover_info, f, indent=4)

    print(f"\nSuccessfully processed {len(all_document_chunks)} total chunks.")
    print(f"Saved chunked data to: {output_path}")
    print(f"Saved cover info to: {cover_path}")
