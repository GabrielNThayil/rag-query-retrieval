# Architecture Overview

## High-Level Workflow
1. **Document Ingestion**: PDFs, DOCX, and emails are uploaded or streamed as blob URLs.
2. **Pre-Processing & Parsing**: Extract, normalize, and chunk text, preserving hierarchy and page numbers.
3. **Embedding & Indexing**: Chunks are embedded and stored in Pinecone/FAISS with metadata.
4. **Query Parsing**: User questions are classified and embedded.
5. **Semantic Retrieval**: Hybrid search (BM25 + dense) fetches top-K candidate clauses.
6. **Clause Matching & Logic Evaluation**: Cross-encoder reranks, rules refine, LLM composes answer.
7. **JSON Response**: API returns answer, supporting clauses, scores, and token stats.

## Component Responsibilities
| Module | Technology | Responsibilities |
|--------|------------|------------------|
| Ingestion | FastAPI, Celery, pdfplumber, python-docx, email | Stream, OCR, tagging |
| Chunker | spaCy, PyMuPDF | Chunking, metadata enrichment |
| Embedding | OpenAI, Pinecone/FAISS | Embedding, upsert |
| Query Parser | GPT-4, pydantic | Intent/entity extraction |
| Retrieval | Pinecone, BM25 | Hybrid search |
| Matcher | Sentence-BERT, regex | Rerank, validate |
| Logic | Durable Rules, GPT-4 | Logic evaluation |
| Response | GPT-4, Jinja2 | Compose answer |
| API | FastAPI, Postgres | Endpoint, auth |
| Observability | Prometheus, OpenTelemetry | Monitoring |

## Data Processing Flow
```mermaid
flowchart TD
    A[Upload Blob URL] --> B{File Type}
    B -->|PDF| C[PDF Text + OCR]
    B -->|DOCX| D[DOCX Text]
    B -->|Email| E[Email Body + Attachments]
    C & D & E --> F[Chunk & Metadata]
    F --> G[Embedding Vector]
    G --> H[(Pinecone/FAISS)]
```

## Query Processing Flow
```mermaid
sequenceDiagram
    participant User
    participant API
    participant Parser
    participant VectorDB
    participant Matcher
    participant LLM
    User->>API: POST /hackrx/run
    API->>Parser: Parse questions
    Parser-->>API: intent, entities
    API->>VectorDB: hybrid search(emb, filters)
    VectorDB-->>API: top-K chunks
    API->>Matcher: rerank & rules
    Matcher-->>API: best clauses
    API->>LLM: reason answer, rationale
    LLM-->>API: JSON answer
    API->>User: JSON response
```

## JSON Output Schema
See `app/api/schemas.py`. 