.PHONY: build
build:
	docker compose up -d ollama
	docker compose exec ollama ollama pull nomic-embed-text
	docker compose exec ollama ollama pull qwen3:4b-instruct

.PHONY: up
up:
	docker compose up -d

.PHONY: embed
embed:
	docker compose exec embedder python ollamaEmbedder.py

.PHONY: ask
ask:
	docker compose exec embedder python ollamaQuestionEmbedder.py
