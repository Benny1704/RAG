# Form 8-K Graph RAG Analyst

Built by **BENEDICT THOMAS M**  
GitHub: [Benny1704/RAG](https://github.com/Benny1704/RAG.git)

This project is a local Graph RAG application for analysing SEC Form 8-K filings. It fetches filings from EDGAR, downloads the filing documents, breaks them into meaningful chunks, stores them in Neo4j with vector embeddings, and lets you ask questions about the filing through a Streamlit chat interface.

In simple terms: load a company filing, ask a question, and get an answer grounded in the actual filing content.

## What It Does

- Fetches Form 8-K filings from SEC EDGAR using a company name or ticker.
- Downloads filing HTML attachments and stores them locally while processing.
- Splits filings into section-aware text chunks, table chunks, and image-description chunks.
- Creates embeddings using Sentence Transformers.
- Stores the filing structure in Neo4j as a graph.
- Uses Neo4j vector search to retrieve relevant filing chunks.
- Uses Ollama to generate answers from retrieved context.
- Shows source chunks so answers can be traced back to the filing.

## How The Workflow Works

```text
User enters company/date
        |
Fetch Form 8-K from SEC EDGAR
        |
Download HTML attachments
        |
Chunk text, tables, images, and cover-page data
        |
Generate embeddings
        |
Store Filing -> Document -> Section -> Chunk graph in Neo4j
        |
User asks a question
        |
Retrieve relevant chunks using vector search
        |
Ollama generates a grounded answer
```

## Tech Stack

- Python
- Streamlit
- Neo4j / Neo4j Aura
- Ollama
- Sentence Transformers
- edgartools
- unstructured
- pandas

## Project Structure

```text
main/
  app/
    configuration/
      config.py
    extraction/
      form_extraction.py
      attachment_extraction.py
    transformation/
      section_chunks.py
      image_processing.py
      graph_creation.py
    generation/
      retrieval.py
      answer.py
    streamlit_app.py
    workflow.py
  .env.example
  pyproject.toml
  uv.lock
```

## Setup

Create and activate a virtual environment:

```powershell
cd main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install ollama docling edgartools neo4j sentence-transformers streamlit tabulate "unstructured[html]" python-dotenv beautifulsoup4 requests pandas
```

Create a `.env` file inside `main/` using `.env.example` as the guide:

```env
IDENTITY="Your Name your.email@example.com"

NEO4J_URI="neo4j+s://your-instance.databases.neo4j.io"
NEO4J_USERNAME="your-username"
NEO4J_PASSWORD="your-password"
NEO4J_DATABASE="your-database"

EMBEDDINGMODEL="all-MiniLM-L6-v2"
OLLAMA_HOST="http://localhost:11434"
LLMMODEL="llama3.2"
VISIONMODEL="qwen3-vl:2b"
```

Do not commit the real `.env` file. It contains private credentials.

## Ollama Models

Install Ollama from:

```text
https://ollama.com/download
```

Then pull the required models:

```powershell
ollama pull llama3.2
ollama pull qwen3-vl:2b
```

On Windows, if `ollama` is not available in PowerShell, use:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull llama3.2
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen3-vl:2b
```

## Run The App

From the `main/` folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app\streamlit_app.py
```

Then open the Streamlit URL shown in the terminal.

## GitHub Remote

To connect this local project to GitHub:

```powershell
git remote add origin https://github.com/Benny1704/RAG.git
git branch -M main
git push -u origin main
```

## Notes

This project is meant to run locally with your own Neo4j Aura credentials and local Ollama models. Generated filing data, virtual environments, cache folders, and secret files are ignored by Git so the repository stays clean and safe to publish.
