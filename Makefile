.PHONY: build
build:
	docker compose up -d --build

.PHONY: up
up:
	docker compose up -d

.PHONY: embed
embed:
	docker compose exec embedder python ollamaParser.py
	docker compose exec embedder python ollamaEmbedder.py

.PHONY: ask
ask:
	docker compose exec embedder python ollamaQuestionEmbedder.py

.PHONY: down
down:
	docker compose down

.PHONY: remove
remove:
	docker compose down -v
