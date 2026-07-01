from configuration.config import ollama_host, identity, vision_model
from bs4 import BeautifulSoup
from ollama import Client
import requests
import base64
import os


_VISION_PROMPT = """
    You are an expert Data Interpreter and RAG Knowledge Encoder. Your objective is to create a complete, lossless text replica of this image. The downstream system CANNOT see this image, so your output must contain every single piece of information required to answer any question about it.

    ### 1. EXHAUSTIVE TRANSCRIPTION (Zero Data Loss)
    - Transcribe all text, numbers, metrics, ticker symbols, and labels exactly.
    - Convert all visual grids, financial summaries, and matrices into strict Markdown tables. Do not skip any rows, columns, or footnotes.

    ### 2. CHART & DIAGRAM TRANSLATION
    - If there is a chart or graph, extract the underlying data points into a text list.
      - Example: Instead of "A bar chart showing revenue," output "Revenue Data: 2021=$10M, 2022=$15M, 2023=$20M."
    - For infographics (like Venn diagrams or process flows), explicitly state the intersections and relationships.
      - Example: "The Venn diagram intersection of 'Position' and 'Helium' states: Westernmost large-scale helium and CO2 hub in the U.S."

    ### 3. GRAPH RELATIONSHIPS (Nodes & Edges)
    - List key structural and geographic relationships in [Node] -> [Relationship] -> [Node] format to support Graph retrieval.
    - Example: [Cut Bank Field] -> [LOCATED_IN] -> [Montana].

    ### 4. RETRIEVAL TRIGGERS (HyDE)
    - Generate 3 to 5 highly specific questions that this text chunk perfectly answers, serving as semantic search magnets.
"""

def _describe_image_bytes(image_bytes: bytes) -> str:
    client = Client(host=ollama_host)
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    response = client.chat(
        model=vision_model,
        messages=[{"role": "user", "content": _VISION_PROMPT, "images": [b64]}],
        think=False,
        options={"temperature": 0.1, "num_ctx": 32768, "num_predict": 4096},
    )
    return response.message.content


def extract_and_describe_images(
    file_path: str,
    document_id: str,
    base_url: str,
    chunk_start_index: int,
) -> list[dict]:
    """
    Parse HTML file, download each <img>, describe it with the vision LLM.
    Returns ImageChunk dicts with the same structure as text/table chunks.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        html_content = f.read()

    soup = BeautifulSoup(html_content, "html.parser")
    img_tags = soup.find_all("img")

    if not img_tags:
        return []

    headers = {"User-Agent": identity}
    image_chunks = []
    idx = chunk_start_index

    for img in img_tags:
        src = (img.get("src") or "").strip()
        if not src or src.startswith("data:"):
            continue

        image_url = (base_url + src) if not src.startswith("http") else src

        try:
            resp = requests.get(image_url, headers=headers, timeout=30)
            if resp.status_code != 200:
                print(f"  [image] Skipped {os.path.basename(src)}: HTTP {resp.status_code}")
                continue

            print(f"  [image] Describing {os.path.basename(src)}...")
            description = _describe_image_bytes(resp.content)

            if description and description.strip():
                image_chunks.append({
                    "chunk_id":       f"{document_id}_img_{idx}",
                    "chunk_index":    idx,
                    "document_id":    document_id,
                    "section":        "Image",
                    "type":           "ImageChunk",
                    "text":           description.strip(),
                    "table_markdown": None,
                    "image_source":   image_url,
                })
                idx += 1

        except Exception as e:
            print(f"  [image] Failed to process {os.path.basename(src)}: {e}")

    return image_chunks
