# LLM-Powered Query–Retrieval System (RAG)

[![tests](https://github.com/GabrielNThayil/rag-query-retrieval/actions/workflows/tests.yml/badge.svg)](https://github.com/GabrielNThayil/rag-query-retrieval/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A Retrieval-Augmented Generation (RAG) service for clause-level question answering over insurance, legal,
HR and compliance documents. Give it a document and a list of questions; it finds the relevant clauses and
returns answers with the reasoning and the source clauses they came from.

Python · FastAPI · OpenAI (`text-embedding-3-large`, chat model) · Pinecone or FAISS · BM25 · spaCy · Redis · Docker

## How it works

```
document (PDF / DOCX / email)
   │  ingestion        app/ingestion   parse text, pages, structure
   ▼
chunks                 app/chunking    semantic chunking (spaCy) + metadata (section, page, hierarchy)
   │
   ▼
embeddings             app/embedding   OpenAI embeddings → Pinecone (or local FAISS)
   │
question ──► query parsing  app/query      intent + entities, query embedding
   │
   ▼
hybrid retrieval       app/retrieval   BM25 keyword scores + dense vector similarity, fused
   │
   ▼
clause matching        app/matching    reranking + rule checks on candidate clauses
   │
   ▼
answer generation      app/response    LLM answer with rationale and source clauses
```

Around that pipeline:

- **API** (`app/api`): FastAPI with bearer-token auth, request validation and rate limiting
  (`app/middleware`).
- **Reliability** (`app/utils`): retries with exponential/linear/fixed backoff and jitter, circuit breakers
  for OpenAI and Pinecone calls, and graceful-degradation fallbacks when a dependency is down.
- **Caching** (`app/cache`): Redis response cache.
- **Observability** (`app/observability`, `app/api/monitoring.py`): Prometheus metrics, OpenTelemetry
  tracing, liveness/readiness health checks.

More detail in [`docs/architecture.md`](docs/architecture.md).

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/hackrx/run` | Answer a list of questions about a document (by URL) |
| POST | `/hackrx/run/detailed` | Same, with retrieved clauses, scores and timings |
| POST | `/documents/upload` | Upload a document for processing |
| GET | `/health`, `/health/live`, `/health/ready` | Health checks |
| GET | `/metrics`, `/metrics/prometheus` | Metrics |

Requests need an `Authorization: Bearer <64-character hex token>` header.

## Running it

Requirements: Python 3.11, an OpenAI API key, and either a Pinecone index or local FAISS.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp config/production.env .env        # then fill in your keys (OPENAI_API_KEY, PINECONE_*, AUTH_SECRET_KEY, ...)
uvicorn app.api.main:app --reload --port 8000
```

Or build the production image:

```bash
docker build -f Dockerfile.prod -t rag-query-retrieval .
docker run --env-file .env -p 8000:8000 rag-query-retrieval
```

`docker-compose.prod.yml` describes a full production stack (API, Redis, Postgres, Nginx, Jaeger,
Prometheus, Grafana). It expects Nginx, Prometheus/Grafana and database-init config files that are not
included in this repository, so treat it as a template.

## Tests

```bash
pip install pydantic pydantic-settings pytest pytest-asyncio
pytest
```

The unit tests cover the retry/backoff logic, the circuit breaker state machine and the input validators,
and run without any API keys. CI runs them on every push.

## Project layout

```
app/
  api/            FastAPI app, auth, schemas, monitoring endpoints
  ingestion/      document parsing
  chunking/       semantic chunking + metadata
  embedding/      embedding pipeline and vector store (Pinecone / FAISS)
  query/          query parsing and embedding
  retrieval/      hybrid BM25 + vector retrieval
  matching/       reranking and rule-based clause validation
  response/       answer generation and formatting
  cache/          Redis caching
  middleware/     rate limiting
  observability/  metrics and tracing
  utils/          retries, circuit breakers, graceful degradation, validation, errors
config/           environment template
docs/             architecture notes
tests/            unit tests
```

## License

MIT, see [LICENSE](LICENSE).
