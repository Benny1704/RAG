from ollama import Client
from configuration.config import ollama_host, llm_model
from generation.retrieval import (
    is_cover_question,
    get_cover_info,
    retrieve_chunks,
    build_context,
    build_cover_context,
)


SYSTEM_PROMPT = """You are a financial analyst specialising in SEC Form 8-K filings.
Answer the user's question using ONLY the filing excerpts provided.
- Cite specific figures and section names where relevant.
- If the context does not contain enough information, say so clearly.
- Be concise and factual."""


def answer_question(
    question: str,
    accession_number: str,
    company_name: str,
    top_k: int = 8,
) -> tuple[str, list[dict]]:
    """
    Routes to the right retrieval path based on the question type:
    - Cover/registrant questions → CoverInfo node (exact structured data)
    - All other questions        → vector search over chunks
    Returns (answer_text, source_chunks).
    """
    if is_cover_question(question):
        cover = get_cover_info(accession_number)
        if cover:
            context = build_cover_context(cover)
            chunks = []
        else:
            # CoverInfo not yet in graph (old ingest); fall back to vector search
            chunks = retrieve_chunks(question, accession_number, top_k=top_k)
            context = build_context(chunks)
    else:
        chunks = retrieve_chunks(question, accession_number, top_k=top_k)
        context = build_context(chunks)

    user_message = (
        f"Company: {company_name}\n\n"
        f"Relevant excerpts from the Form 8-K filing:\n\n"
        f"{context}\n\n"
        f"Question: {question}"
    )

    client = Client(host=ollama_host)
    response = client.chat(
        model=llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
    )

    return response.message.content, chunks
