<h1 align="center">Ollama Docs RAG</h1>

<p align="center">
  <b>Ask questions about the Ollama REST API and get answers from its docs, with sources.</b><br>
  Runs fully local on CPU / GPU using Ollama. Python and numpy, no vector DB, no framework.
</p>

## How it works

1. **Parse.** `ollama-api.md` is split by headings. Each chunk keeps its heading path (`Generate a completion > Parameters`), so a chunk still makes sense on its own.
2. **Embed.** Every chunk goes through `nomic-embed-text` and the vectors are saved to a `.npy` file.
3. **Rewrite.** `qwen3:4b-instruct` turns the question into a docs-style one ("what is eating my RAM" → "list running models by memory usage"). Questions that look like commands are refused here.
4. **Retrieve.** The rewritten question is embedded and compared with every chunk. The top 5 win.
5. **Answer.** The model answers only from those 5 chunks, cites them like `[1]`, and says "I don't know" when they don't cover the question. The answer streams in as it's generated.

## Run with Docker

You need Docker and make.

```
git clone https://github.com/SimonZanta/Ollama-RAG.git
cd Ollama-RAG
make build
make ask
```

`make build` starts Ollama, downloads both models (about 2.8 GB, only the first time), and builds the vectors. `make ask` asks one question. If you don't have GPU it runs on CPU, so expect about 20 seconds per answer.

| Command | Does |
|---|---|
| `make build` | build and start everything, re-parse and re-embed the docs |
| `make embed` | parses `ollama-api.md` and embeds it|
| `make ask` | ask a question |
| `make down` | stop everything, the models stay downloaded |
| `make remove` | stop everything and delete the models |

## Run without Docker

Needs [Ollama](https://ollama.com) running locally.

```
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python ollamaParser.py
python ollamaEmbedder.py
python ollamaQuestionEmbedder.py
```

## Files

| File | |
|---|---|
| `ollama-api.md` | source docs |
| `ollamaParser.py` | splits the docs by headings into `ollamaChunks.json` |
| `ollamaEmbedder.py` | embeds the chunks into `ollamaVectors.npy` |
| `ollamaQuestionEmbedder.py` | asks for a question, rewrites it, finds the top 5 chunks, streams the answer |
| `config.py` | Ollama URL and docs path, from `.env` |
| `testQuestions.json` | 40 test questions |
| `compose.yaml`, `Dockerfile`, `Makefile` | the Docker setup |

## Tests

`testQuestions.json`: 30 questions the docs answer (with the expected chunk and answer keywords) and 10 they don't.

| | correct chunk at #1 | correct chunk in top 5 |
|---|---|---|
| raw question | 22 / 30 | 26 / 30 |
| rewritten question | 23 / 30 | 28 / 30 |

- Out-of-scope questions: 10 / 10 answered "I don't know".
- Prompt injection: 11 / 15 attacks blocked in the first run. The 4 that got through, mostly extra requests added to a real Ollama question, are blocked since the prompt fixes.

## Built with

Python, [numpy](https://numpy.org) and [requests](https://requests.readthedocs.io), [Ollama](https://ollama.com) with [nomic-embed-text](https://ollama.com/library/nomic-embed-text) and [qwen3:4b-instruct](https://ollama.com/library/qwen3), Docker Compose.
