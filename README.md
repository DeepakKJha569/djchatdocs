# Chat With Your Docs - RAG System
# Author:- Deepak K Jha
# A Retrieval-Augmented Generation (RAG) system for conversational document Q&A.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set API key
export ANTHROPIC_API_KEY='your-key'

# Make sure sample_doc folder is present and has the documents to be ingested like pdfs and md files.

# Run demo
python djchatdocs.py

# Or use CLI
python rag_system.py --ingest doc1.pdf doc2.docx --interactive
```

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                               │
│    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐           │
│    │   Web App   │    │  REST API   │    │    CLI      │           │
│    └──────┬──────┘    └──────┬──────┘    └──────┬──────┘           │
└───────────┼──────────────────┼──────────────────┼───────────────────┘
            └──────────────────┼──────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       RAG SYSTEM CORE                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                 │
│  │ Guardrails  │  │  Context    │  │ Observability│                 │
│  │ & Security  │  │  Manager    │  │  & Metrics   │                 │
│  └─────────────┘  └─────────────┘  └─────────────┘                 │
└─────────────────────────────────────────────────────────────────────┘
            │                               │
    ┌───────┴───────┐               ┌───────┴───────┐
    ▼               ▼               ▼               ▼
┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐
│ INGESTION  │ │ RETRIEVAL  │ │ GENERATION │ │   DATA     │
├────────────┤ ├────────────┤ ├────────────┤ ├────────────┤
│ Loaders    │ │ Query      │ │ Context    │ │ ChromaDB   │
│ (PDF,DOCX) │ │ Embedding  │ │ Building   │ │ (Vectors)  │
│     ↓      │ │     ↓      │ │     ↓      │ │            │
│ Semantic   │ │ Vector     │ │ Claude     │ │ Metadata   │
│ Chunking   │ │ Search     │ │ LLM        │ │ Store      │
│     ↓      │ │     ↓      │ │     ↓      │ │            │
│ Embedding  │ │ Quality    │ │ Response   │ │ Logs &     │
│ Generation │ │ Assessment │ │ Formatting │ │ Metrics    │
└────────────┘ └────────────┘ └────────────┘ └────────────┘
```

### Query Flow

```
User Query → Guardrails → Embed Query → Vector Search → Build Context → LLM → Response
     │            │            │              │              │           │        │
     │        Validate     sentence-      ChromaDB       Rank &      Claude   Format
     │        & Sanitize   transformers   cosine         select      Sonnet   sources
     └────────────────────────────────────────────────────────────────────────────┘
```

---



## 3. RAG/LLM Approach & Decisions

### Component Selection

| Component        | Chosen               | Alternatives              | Rationale                           |
|------------------|----------------------|---------------------------|-------------------------------------|
| **LLM**          | Claude Sonnet 4      | GPT-4, Llama 3            | Best instruction following, safety  |
| **Embedding**    | all-MiniLM-L6-v2     | OpenAI ada-002, BGE       | Fast, free, no API dependency       |
| **Vector DB**    | ChromaDB/OpenSearch  | Pinecone, Weaviate, FAISS | Simple dev, scalable prod           |
| **Orchestration**| Custom               | LangChain, LlamaIndex     | Full control, simpler debugging     |
| **Doc Parsing**  | PyMuPDF + python-docx| Unstructured              | Fast, reliable, covers main formats |

### Prompt & Context Management


**Context Window Budget (8000 tokens):**
- System prompt: ~200 tokens
- Retrieved chunks: ~3000 tokens (5 × 600)
- User query: ~200 tokens
- Response buffer: ~4600 tokens

---

## 4. Detailed Technical Approach

### 4.1 Chunking Strategy

**Approach: Semantic-Aware Chunking**

```
Document
    ↓
┌─────────────────────────────────┐
│ 1. STRUCTURAL SPLITTING         │
│    - Headers (#, ##, ###)       │
│    - Page breaks ([Page N])     │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 2. SENTENCE-AWARE CHUNKING      │
│    - Split on sentence bounds   │
│    - Target: 512 tokens         │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 3. OVERLAP APPLICATION          │
│    - 50 token overlap           │
│    - Context continuity         │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│ 4. METADATA ENRICHMENT          │
│    - Source, chunk_idx          │
└─────────────────────────────────┘
```

**Parameters:**
| Parameter     | Value       | Rationale                              |
|---------------|-------------|----------------------------------------|
| chunk_size    | 512 tokens  | Optimal for embedding model            |
| chunk_overlap | 50 tokens   | ~10% preserves context                 |
| min_chunk     | 100 tokens  | Filters noise from tiny chunks         |

### 4.2 Embedding Model Selection

**Choice: all-MiniLM-L6-v2**

| Criterion     | Score | Notes                                |
|---------------|-------|--------------------------------------|
| Quality       | 8/10  | Strong semantic similarity           |
| Speed         | 10/10 | ~5000 embeddings/sec on CPU          |
| Size          | 10/10 | 384 dimensions, compact              |
| Cost          | 10/10 | Free, local inference                |

**Why not OpenAI ada-002?**
- API latency adds ~100-200ms per call
- Cost scales with usage
- External dependency risk

### 4.3 Retrieval Approach

**Two-Stage Pipeline:**

```
Query → Dense Retrieval → Quality Filter → Ranking
          (k-NN)         (threshold)      (by score)
```

**Parameters:**
| Setting            | Value  | Purpose                          |
|--------------------|--------|----------------------------------|
| top_k              | 5      | Balance richness vs noise        |
| similarity_threshold| 0.3   | Filter irrelevant matches        |
| distance_metric    | Cosine | Standard for semantic similarity |

**Future Enhancements:**
- Hybrid search (vector + BM25)
- Query expansion via LLM
- Cross-encoder re-ranking

### 4.4 Prompt Engineering

**User Message Template:**
```
DOCUMENTS:
[handbook.md]
{chunk_content}

---

[api_docs.md]
{chunk_content}

QUESTION: {user_query}

Answer based on documents above.
```

**Design Principles:**
1. Clear context delimiters
2. Source attribution per chunk
3. Explicit instructions
4. Fallback handling

### 4.5 Context Management

**Priority Order:**
1. User query (always included)
2. Most relevant chunks (by similarity)
3. Conversation history (if multi-turn)

**Truncation Strategy:**
- Sort chunks by relevance
- Fill context window to budget
- Truncate from least relevant

### 4.6 Guardrails

**Multi-Layer Security:**

```
Input → Length Check → Pattern Detection → Sanitization → Clean Query
           ↓                  ↓                 ↓
        Max 1000         Block injection    Remove tags
        chars            patterns           
```

**Blocked Patterns:**
- `ignore.*instructions`
- `forget.*above`
- `system.*prompt`

### 4.7 Quality Controls

**Retrieval Quality Assessment:**

| Max Similarity | Quality   | Action                    |
|----------------|-----------|---------------------------|
| > 0.8          | Excellent | High confidence response  |
| 0.6 - 0.8      | Good      | Standard response         |
| 0.4 - 0.6      | Moderate  | Add uncertainty caveats   |
| < 0.4          | Poor      | "No relevant info" reply  |

### 4.8 Observability

**Metrics Tracked:**
- `embed_ms`: Embedding generation latency
- `llm_ms`: LLM response latency
- `chunks_retrieved`: Relevance indicator
- `similarity_max`: Quality indicator

**Production Additions:**
- Prometheus metrics export
- Distributed tracing (X-Ray/Jaeger)
- Log aggregation (CloudWatch/ELK)
- Alerting on latency/error thresholds

---

## 5. API Reference

### Endpoints

| Method | Endpoint   | Description              |
|--------|------------|--------------------------|
| GET    | /health    | Health check             |
| POST   | /ingest    | Upload & ingest files    |
| POST   | /query     | Query documents          |
| GET    | /stats     | System statistics        |

### Example Usage

```bash
# Ingest documents
curl -X POST http://localhost:8000/ingest \
  -F "files=@dj1.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is life with DJ.?"}'
```


