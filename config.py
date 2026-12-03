import os

from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434')
DOCS_PATH = os.environ.get('DOCS_PATH', './ollama-api.md')
