# LLM-Powered Intelligent Query–Retrieval System

This project is a modular, low-latency Retrieval-Augmented Generation (RAG) platform for clause-level question answering over insurance, legal, HR, and compliance documents. It delivers precise, auditable answers with rationale, optimized token usage, and clear API contracts.

## Features
- Document ingestion (PDF, DOCX, email)
- Semantic chunking with metadata
- Hybrid retrieval (BM25 + dense vectors)
- Clause-level matching and logic evaluation
- LLM-powered answer composition with rationale
- FastAPI API layer with authentication
- Observability and explainability
- Dockerized for local and production deployment

## Architecture
See the `docs/architecture.md` for a detailed overview.

## Quickstart
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Set up environment variables (see `.env.example`)
4. Run `docker-compose up` for local deployment
5. Access the API at `http://localhost:8000/hackrx/run`

## Directory Structure
- `app/` - Main application code
- `app/ingestion/` - Document ingestion and parsing
- `app/chunking/` - Chunking and metadata enrichment
- `app/embedding/` - Embedding pipeline
- `app/retrieval/` - Retrieval layer
- `app/matching/` - Clause matcher
- `app/logic/` - Logic evaluator
- `app/response/` - Response composer
- `app/api/` - FastAPI endpoints
- `app/observability/` - Monitoring and logging
- `tests/` - Unit and integration tests
- `docker/` - Docker-related files

## License
MIT 