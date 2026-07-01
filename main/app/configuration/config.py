from neo4j import GraphDatabase
from dotenv import load_dotenv
from pathlib import Path
import os


# Load env variables from the project, without overriding real shell env vars.
APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(APP_DIR / ".env")

identity = os.getenv("IDENTITY")
embedding_model = os.getenv("EMBEDDINGMODEL", "all-MiniLM-L6-v2")

# Supports both the app's old variable names and Neo4j Aura's downloaded names.
db_url = os.getenv("NEO4J_URI")
db_host = os.getenv("NEO4JHOST")
db_user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4JUSER")
db_pwd  = os.getenv("NEO4J_PASSWORD") or os.getenv("NEO4JPWD")
db_name = os.getenv("NEO4J_DATABASE") or os.getenv("NEO4JDB", "neo4j")
ollama_host  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
llm_model    = os.getenv("LLMMODEL", "llama3.2")
vision_model = os.getenv("VISIONMODEL", "qwen3-vl:2b")

# file extensions for extraction,
extensions = ('.html', '.htm')
doc_to_skip = ['.html', '.htm', 'R1.htm', 'R1.html']

# database URL creation,
if not db_url and db_host:
    db_url = db_host if "://" in db_host else f"neo4j://{db_host}"

def get_db_driver():
    """
        create DB driver session for database interactions
        params:
            None
        returns:
            (Driver): for db interactions.
    """
    if not all([db_url, db_user, db_pwd]):
        raise ValueError("Neo4j connection is missing. Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD.")
    return GraphDatabase.driver(uri=db_url, auth=(db_user, db_pwd))
