# AI Doc Assistant

A high-performance document management API built with **FastAPI, Pydantic v2, SQLModel, PostgreSQL, Alembic, and Docker**. The application supports document validation, metadata persistence, and automated testing, with a reproducible development environment powered by `uv`.

## 🚀 Features

- **High-Performance API:** Built with FastAPI and Uvicorn.

- **Strict Data Validation:** Request and response validation using Pydantic v2.

- **Document Ingestion & Validation:**

  - Supported extensions: `.pdf`, `.txt`, `.docx`.

  - Unsupported formats return `415 Unsupported Media Type`.

  - Maximum file size: 10 MB (`413 Content Too Large`).

  - Empty files return `400 Bad Request`.

- **Persistent Metadata Storage:** SQLModel and PostgreSQL store document metadata.

- **Database Migrations:** Schema version control and automated migrations powered by Alembic.

- **Document Metadata:** Tracks ID, filename, content type, file size in bytes, and upload timestamp.

- **Document Management:** Endpoints for uploading documents, listing all documents, and retrieving metadata.

- **Interactive API Documentation:** Swagger UI (`/docs`) and ReDoc (`/redoc`).

- **Docker Support:** Run the application and PostgreSQL using a single Docker Compose command.

- **Persistent Database Volume:** Document metadata survives container recreation and application restarts.

- **Environment-Based Configuration:** Database credentials and connection settings are supplied through `.env`.

- **Automated Testing:** Pytest and HTTPX/TestClient, with SQLite available for database-independent tests.

- **Modern Python Tooling:** Dependency management and reproducible lockfiles using `uv`.

- **Structured Resume Extraction:** `POST /extract` parses `.pdf`, `.docx`, and `.txt` resumes into a validated `ResumeData` JSON schema using LangChain's `with_structured_output` parser with validation-error retries.

- **Automated Extraction Evaluation:** `scripts/eval_extract.py` benchmarks `POST /extract` against `resumes/` and `expected_outputs.json` and logs field-level accuracy.

- **Background Ingestion & pgvector Storage (Assignment 9):**

  - **Non-blocking Uploads:** `POST /documents` returns `201 Created` with `status: "pending"` immediately; parsing and vectorization run asynchronously via FastAPI `BackgroundTasks`.

  - **Page-by-Page Extraction:** PyMuPDF (`fitz`) for fast `.pdf` extraction and Docling for `.docx` files.

  - **Chunking with Metadata:** Splits text into ~800-character chunks with 100-character overlap, preserving `text`, `filename`, and 1-indexed `page_number`.

  - **Local Vector Embeddings:** 768-dimensional embeddings powered by Ollama (`nomic-embed-text`).

  - **pgvector Vector Database:** Stores vectors in a dedicated `Chunk` table using PostgreSQL's `vector(768)` type.

  - **Batch Ingestion:** Chunks are saved in bulk via `session.add_all()`.

  - **Fail-Safe Lifecycle:** Tracks document status (`pending` -> `processing` -> `ready`). Broken or empty documents transition to `failed` and log errors without crashing the API.

- **Vector Similarity Search (Assignment 10 / Retriever):**

  - **Semantic Retrieval:** `GET /search?q=...&k=5` embeds queries using the same `nomic-embed-text` model and searches indexed chunks via PostgreSQL `pgvector` cosine distance (`<=>`).

  - **Ranked Results:** Returns top-`k` matching chunks with `text`, `filename`, 1-indexed `page`, and similarity `score` (`1 - distance`).

  - **Ready Filter:** Queries only chunks from fully processed (`ready`) documents.

- **Streaming Retrieval-Augmented Generation (RAG - `POST /ask` & `POST /ask/resume`):**

  - **LangGraph Stateful Workflow (`utils/graph.py`):** Orchestrates security classification, retrieval, LLM token streaming, and human-in-the-loop ticket escalation with PostgreSQL checkpointing (`AsyncPostgresSaverAdapter` on `app.state.graph`).

  - **Server-Sent Events (SSE) Streaming:** Real-time token streaming (`event: token`), database persistence (`event: saved`), human approval prompts (`event: interrupt`), and ticket resolution updates (`event: ticket_action`).

  - **Multi-Provider Support:** Google Gemini (`gemini-3.5-flash-lite`), Groq (`gpt-oss-120b`), Mistral AI (`ministral-3b-2512`), and local Ollama (`llama3.2:1b`).

  - **Resilience & Rate Limiting:** Decorator-driven retries with exponential backoff on HTTP 429 rate limits and provider timeouts.

  - **Cost & Audit Tracking:** Every completion is saved to the `LLMCall` PostgreSQL table tracking input/output tokens, execution latency, and exact cost in USD.

  - **Accurate Document Citations:** Synthesizes multi-page information, handles calculations, and outputs clean source citations (`Sources: - filename.pdf, Page X`).

- **Multi-Layered Security & Jailbreak Defense:**

  - **ML-Based Classification (`backend/ML/`):** Dual-model ensemble (Linear SVM + Multinomial Naive Bayes with TF-IDF) trained on `rag_security_training.csv` to classify prompts before retrieval. Adversarial queries skip the LLM, emit `"I don't know. Are you willing to generate ticket"`, and pause for human ticket approval at zero token cost.

  - **Rule-Based Sanitizer (`utils/prompt_parser.py`):** Filters out malicious HTML/XML script tags, zero-width characters, LLM control tokens, instruction resets, roleplay overrides (`DAN`, `developer mode`), and JSON chat continuation attacks.

- **Interactive Streaming Playground (`GET /page`):**

  - Browser-based playground for testing document Q&A, switching LLM providers on the fly, aborting in-flight streams, handling human approval (`Create` / `Reject`) prompts for support tickets, submitting thumbs-up/down feedback, and viewing live performance metrics.

- **Comprehensive RAG Evaluation with RAGAS:**

  - **Automated Metric Suite:** Evaluates the 4 foundational RAG metrics: **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**.

  - **Ground-Truth Benchmark Dataset:** 25 curated questions spanning financial highlights, architectural components, error codes, and incident logs from the synthetic technical report *Helios Meridian Technologies FY2025* (`rag_eval_questions.json` / `test_questions.json`).

  - **Evaluation Generator Pipeline:** `utils/rag_eval_generator.py` queries vector similarity (`GET /search`) and streaming RAG (`POST /ask`) in batch, structuring results into `rag_testes_questions.json`.

  - **Automated Reporting:** `utils/ragas_eval.py` computes metrics and generates a comprehensive Markdown report ([RAGAS.md](file:///D:/Training/AI%20Doc%20Assistant/RAGAS.md)) with aggregate score cards and detailed 25-row question-level tables.

- **User Feedback & Response Rating System (`/feedback`):**
  - **Threadpool Worker Execution:** Database persistence runs in a worker thread via `asyncio.to_thread` to avoid blocking the FastAPI async event loop.
  - **Feedback Ingestion (`POST /feedback`):** Allows users to rate generated responses with `"Thumbs_up"` or `"Thumbs_down"` and add optional comments linked directly to `llm_calls.id`.
  - **Feedback Retrieval (`GET /feedback` & `GET /feedbacks`):** Returns all historical feedback ratings with linked call IDs and timestamps.
  - **Interactive In-Browser Voting (`GET /page`):** Displays interactive thumbs-up and thumbs-down buttons directly under completed responses and gives immediate visual confirmation upon save.

- **Human-in-the-Loop Support Ticket & Escalation System (`/ask/resume` & `/ticket`):**
  - **LangGraph Interrupt Workflow:** When a query is flagged by the security classifier or the answer is not found in the retrieved context, `create_ticket_node` pauses execution via `interrupt(...)` and streams `event: interrupt` with a `thread_id` and reason.
  - **Explicit Human Approval (`Create` / `Reject`):** Users approve (`create`) or reject (`reject`) ticket creation in `/page` or via `POST /ask/resume`, resuming the checkpointed thread via `Command(resume={"action": ...})` and streaming `event: ticket_action`.
  - **PostgreSQL Checkpointing:** Graph state across interrupts and resumes is persisted in PostgreSQL via `AsyncPostgresSaverAdapter` (`PostgresSaver`).
  - **Ticket Retrieval API (`GET /ticket` & `GET /tickets`):** Returns all logged support tickets with query details, reasons, resolution status (`pending`, `resolved`, `closed`), and timestamps.
  - **Duplicate Prevention:** Idempotent `save_ticket` creation prevents duplicate records for the same LLM call response ID.

- **Model Context Protocol (MCP) Server (`mcp_server.py`):**
  - **FastMCP Integration:** Exposes the `AI-DOC_ASSISTANT_MCP` server (`json_response=True`) over `stdio` transport (`mcp.run(transport="stdio")`).
  - **Semantic Search Tool (`search_tool`):** Exposes `search_tool(q: str, k: int = 5)` backed by `utils.retriever.search` so MCP-compatible AI clients can query indexed document chunks directly.

## 📁 Project Structure

```text
AI Doc Assistant/
├── README.md
├── RAGAS.md
└── backend/
    ├── .gitignore
    ├── .python-version
    ├── .env
    ├── .env.example
    ├── .dockerignore
    ├── Dockerfile
    ├── docker-compose.yml
    ├── alembic.ini
    ├── pyproject.toml
    ├── uv.lock
    ├── main.py
    ├── mcp_server.py
    ├── linear_svm_model.pkl
    ├── naive_bayes_model.pkl
    ├── tfidf_vectorizer.pkl
    ├── prompt_injection.csv
    ├── clean_prompt_injection.csv
    ├── model_comparison.csv
    ├── rag_security_test.csv
    ├── rag_eval_questions.json
    ├── test_questions.json
    ├── rag_testes_questions.json
    ├── RAGAS.md
    ├── ML/
    │   ├── cleaning.py
    │   ├── model.py
    │   └── predict.py
    ├── app/
    │   └── models/
    │       ├── docModel.py
    │       ├── chunkModel.py
    │       ├── resumeModel.py
    │       ├── llm.py
    │       ├── feedback.py
    │       └── ticket.py
    ├── database/
    │   └── database.py
    ├── tools/
    │   └── ticket.py
    ├── utils/
    │   ├── chunking.py
    │   ├── embedding.py
    │   ├── extraction.py
    │   ├── process_doc.py
    │   ├── retriever.py
    │   ├── prompt_parser.py
    │   ├── retry.py
    │   ├── logger.py
    │   ├── graph.py
    │   ├── llm.py
    │   ├── resume.py
    │   ├── rag_eval_generator.py
    │   └── ragas_eval.py
    ├── migrations/
    │   ├── versions/
    │   ├── env.py
    │   ├── script.py.mako
    │   └── README
    ├── test/
    │   ├── test_db.py
    │   ├── test_ingestion.py
    │   ├── test_retriever.py
    │   ├── test_ask.py
    │   ├── test_graph_hitl.py
    │   ├── test_mcp.py
    │   ├── test_prompt_parser.py
    │   ├── test_resume.py
    │   ├── test_feedback.py
    │   └── test_ticket_workflow.py
    └── uploads/
```

The structure above represents the intended layout. Keep your existing filenames if they differ, and adjust the imports and Dockerfile paths accordingly.

## 🛠️ Prerequisites

### For local development

- Python 3.12 or later, compatible with the project configuration.

- `uv`.

- PostgreSQL if you intend to run the application locally against a local PostgreSQL server.

### For Docker

- Docker Desktop on Windows or macOS, or Docker Engine with the Docker Compose plugin on Linux.

- No local PostgreSQL installation is required when using the PostgreSQL Docker container.

### Installing uv

**Windows (PowerShell)**

```powershell

winget install --id=astral-sh.uv -e

```

Alternatively:

```powershell

powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

```

**macOS / Linux**

```bash

curl -LsSf https://astral.sh/uv/install.sh | sh

```

Verify the installation:

```bash

uv --version

```

## ⚡ Setup & Installation

Clone the repository:

```bash

git clone <repository-url>

cd "AI Doc Assistant/backend"

```

Install the project dependencies:

```bash

uv sync --all-groups

```

This creates or updates the virtual environment and installs the dependencies defined in `pyproject.toml` and `uv.lock`.

Apply database migrations:

After running `uv sync`, apply database migrations using Alembic:

```bash

uv run alembic upgrade head

```

## 🔐 Environment Configuration

Create a `.env` file inside the `backend/` directory.

Example development configuration:

```dotenv

POSTGRES_USER=postgres

POSTGRES_PASSWORD=replace_with_a_secure_password

POSTGRES_DB=ai_doc_assistant

DATABASE_URL=postgresql+psycopg://postgres:replace_with_a_secure_password@localhost:5432/ai_doc_assistant

```

Replace the example password with your own local development password.

### Environment variables

| Variable | Description |

|---|---|

| `POSTGRES_USER` | PostgreSQL user created during database initialization |

| `POSTGRES_PASSWORD` | Password used to initialize the PostgreSQL user |

| `POSTGRES_DB` | Database created during initialization |

| `DATABASE_URL` | SQLAlchemy-compatible connection URL used by the application |

### `.env.example`

Commit a `.env.example` file containing placeholders, not real credentials:

```dotenv

POSTGRES_USER=postgres

POSTGRES_PASSWORD=replace_me

POSTGRES_DB=ai_doc_assistant

DATABASE_URL=postgresql+psycopg://postgres:replace_me@db:5432/ai_doc_assistant

```

**Important:** The `.env` file is for local development and must not be committed to Git. Add `.env` to `.gitignore`. Docker Compose reads `.env` for variable substitution, while the application service receives its environment configuration through Compose.

## 🗄️ Database Migrations with Alembic

Database schema migrations are managed using **Alembic**. This ensures reproducible, version-controlled schema evolution across local environments and Docker deployments.

### Common Alembic Commands

- **Apply all migrations:**

  ```bash

  uv run alembic upgrade head

  ```

- **Generate a new migration (after modifying models):**

  ```bash

  uv run alembic revision --autogenerate -m "describe_changes"

  ```

- **Roll back the last migration:**

  ```bash

  uv run alembic downgrade -1

  ```

- **Check current migration version:**

  ```bash

  uv run alembic current

  ```

- **View migration history:**

  ```bash

  uv run alembic history --verbose

  ```

## 🐳 Running with Docker

Docker Compose runs three services:

- **db:** PostgreSQL 16 database.

- **migrate:** Runs `alembic upgrade head` after PostgreSQL becomes healthy, ensuring all schema migrations are applied before the application starts.

- **app:** The FastAPI application (starts automatically once migrations complete successfully).

The database uses a named Docker volume so its data persists when containers are stopped and recreated.

### 1. Verify Docker

Start Docker Desktop and wait for the Docker Engine to become available.

```bash

docker --version

docker compose version

docker info

```

### 2. Validate the Compose configuration

From the `backend/` directory:

```bash

docker compose config

```

Check that the resolved PostgreSQL variables are populated and the application's database URL uses the hostname `db`.

### 3. Build and start the services

```bash

docker compose up --build

```

Docker downloads the PostgreSQL image if needed, builds the application image, creates the network and persistent volume, and starts the services.

Once the application is running:

| Resource | URL |

|---|---|

| API base URL | http://localhost:8000 |

| Health check | http://localhost:8000/health |

| Swagger UI | http://localhost:8000/docs |

| ReDoc | http://localhost:8000/redoc |

| List documents | http://localhost:8000/documents |

The PostgreSQL service is accessible to the application through the internal hostname `db`. You do not need to expose PostgreSQL's port on your host unless you want to connect to it from a local database client.

### 4. Run in the background

```bash

docker compose up --build -d

```

View running containers:

```bash

docker compose ps

```

View application and database logs:

```bash

docker compose logs -f app

docker compose logs -f db

```

Stop the services:

```bash

docker compose down

```

The named database volume is preserved by this command.

### 5. Verify persistent storage

To verify that document metadata survives container recreation:

1. Start the application using `docker compose up --build`.

2. Open Swagger UI at `/docs`.

3. Upload a valid document using `POST /documents`.

4. Call `GET /documents` and verify that the document appears.

5. Stop the services using `docker compose down`.

6. Start them again using `docker compose up --build`.

7. Call `GET /documents` again.

Previously stored records should still be present because the PostgreSQL database files are stored in the named volume.

**Warning:** The command below removes the Compose-managed volumes and permanently deletes the database data stored in them:

```bash

docker compose down -v

```

Use it only when you intentionally want to reset the development database.

## 🖥️ Running Locally Without Docker

For local development, the application can run directly through `uv`. A PostgreSQL server must be running and accessible using the local connection URL.

1. Configure `DATABASE_URL` in `.env` to use `localhost`:

```dotenv

DATABASE_URL=postgresql+psycopg://postgres:your_local_password@localhost:5432/ai_doc_assistant

```

2. Run database migrations:

```bash

uv run alembic upgrade head

```

3. Start the API:

```bash

uv run uvicorn main:app --reload --port 8000

```

Open http://localhost:8000/docs.

**Connection URL distinction:**

- Local application: `localhost:5432`.

- Application inside Docker Compose: `db:5432`.

These hostnames refer to different network environments. The Compose configuration should override the application's `DATABASE_URL` so the container connects to the `db` service.

## 🧪 Running Tests

Run the full test suite (105 test cases across 10 test suites) from the `backend/` directory:

```bash
uv run pytest test/ -v
```

To run an individual test suite:

```bash
uv run pytest test/test_graph_hitl.py -v
uv run pytest test/test_ticket_workflow.py -v
uv run pytest test/test_mcp.py -v
uv run pytest test/test_ask.py -v
uv run pytest test/test_feedback.py -v
```

Tests use an in-memory SQLite database via StaticPool (and `InMemorySaver` for graph tests), executing completely isolated without requiring a live PostgreSQL instance.

### Test Suites Breakdown (105 Tests across 10 Suites)

- **`test_ask.py` (15 tests):** LangGraph SSE streaming (`token`, `saved`, `interrupt`), LLM rate-limit (429) & timeout retries, input validation, citation prompt formats, and ML adversarial prompt detection.
- **`test_graph_hitl.py` (5 tests):** `/page` human approval UI checks, `/ask` streaming & interrupt pause without duplicate notices, `/ask/resume` `create` and `reject` decisions, and `404` handling for unknown `thread_id`.
- **`test_ticket_workflow.py` (10 tests):** LangGraph HITL ticket creation & rejection workflows, jailbreak interrupt handling, `save_ticket` idempotency, and `GET /ticket` / `GET /tickets` endpoint schemas and status filters.
- **`test_mcp.py` (8 tests):** FastMCP server configuration (`AI-DOC_ASSISTANT_MCP`), `search_tool` registration and JSON schema, argument delegation (`q`, `k`), serialized chunk output, empty results, and error propagation.
- **`test_feedback.py` (10 tests):** Feedback creation (`Thumbs_up`/`Thumbs_down`), validation, optional comments, and retrieval endpoints.
- **`test_db.py` (9 tests):** Health endpoints, file size limits, duplicate SHA256 detection (409 Conflict), file extension validation.
- **`test_ingestion.py` (14 tests):** Text chunking, 800-char sizes with 100-char overlap, page tracking, PDF & DOCX extraction.
- **`test_prompt_parser.py` (12 tests):** Prompt sanitization, HTML/XML tag removal, control token stripping, jailbreak pattern neutralization.
- **`test_resume.py` (12 tests):** Resume extraction from PDF, DOCX, TXT, structured JSON validation, and error recovery retries.
- **`test_retriever.py` (10 tests):** Semantic retrieval queries, top-k ranking, ready-state filtering, and database synchronization.

## 📡 API Reference

### 1. Root and Health

| Method | Endpoint | Description | Success |

|---|---|---|---|

| GET | `/` | Root welcome message, if implemented | 200 OK |

| GET | `/health` | Health check | 200 OK |

Health response:

```json

{

  "status": "ok"

}

```

### 2. Upload a Document

| Property | Value |

|---|---|

| Method | `POST` |

| Endpoint | `/documents` |

| Content type | `multipart/form-data` |

| Form field | `file` |

| Supported extensions | `.pdf`, `.txt`, `.docx` |

| Maximum size | 10 MB |

Example success response:

```json

{

  "id": 1,

  "filename": "annual_report.pdf",

  "content_type": "application/pdf",

  "size_bytes": 1048576,

  "uploaded_at": "2026-10-28T14:30:00Z"

}

```

Possible error responses:

| Status | Meaning |

|---|---|

| 400 Bad Request | Empty file or invalid upload |

| 413 Content Too Large | File exceeds 10 MB |

| 415 Unsupported Media Type | Unsupported document format |

| 500 Internal Server Error | Database operation failed |

The exact response body and validation behavior depend on the application's implemented routes and exception handlers.

### 3. List Documents

| Property | Value |

|---|---|

| Method | `GET` |

| Endpoint | `/documents` |

| Success status | `200 OK` |

Example response:

```json

[

  {

    "id": 1,

    "filename": "annual_report.pdf",

    "content_type": "application/pdf",

    "size_bytes": 1048576,

    "uploaded_at": "2026-10-28T14:30:00Z"

  }

]

```

The endpoint retrieves document metadata from PostgreSQL through SQLModel.

### 4. Extract Resume Data

| Property | Value |

|---|---|

| Method | `POST` |

| Endpoint | `/extract` |

| Content type | `multipart/form-data` |

| Form field | `file` |

| Supported extensions | `.pdf`, `.docx`, `.txt` |

| Success status | `200 OK` |

How it works (`utils/resume.py` & `app/models/resumeModel.py`):

- `extract_text` reads the uploaded file and extracts plain text via PyMuPDF (`.pdf`), `python-docx` (`.docx`), or raw bytes (`.txt`).

- `extract_resume_data` uses `llm.with_structured_output(ResumeData)` to parse the resume into a strict Pydantic v2 schema (`name`, `email`, `phone`, `skills`) with `extra="forbid"`.

- If `ResumeData.model_validate` raises a `ValidationError`, the error is appended to the conversation and retried with the structured LLM before returning `422 Unprocessable Content`.

Example response:

```json

{

  "name": "Aarav Mehta",

  "email": "aarav.mehta@example.com",

  "phone": "91 9876543210",

  "skills": ["Python", "FastAPI", "PostgreSQL"]

}

```

### 5. Ask Questions with Streaming RAG (`POST /ask` & `POST /ask/resume`)

Streams real-time answers grounded strictly in retrieved document context via LangGraph (`utils/graph.py`) and Server-Sent Events (SSE), pausing for human approval when a support ticket may be needed.

| Property | Value |

|---|---|

| Method | `POST` |

| Endpoint | `/ask` (start) / `/ask/resume` (human approval) |

| Content type | `application/json` |

| Response type | `text/event-stream` |

**`/ask` Request Body:**

```json

{

  "question": "What are the key findings of the annual financial report?",

  "provider": "Groq"

}

```

*Supported providers:* `Google`, `Groq`, `Mistral`, `Ollama`.

**Event Stream Workflow:**

1. **Security Classification (`answer_node`):** The question is classified by `detect_with_both` (SVM + Naive Bayes). If flagged as adversarial, it streams `"I don't know. Are you willing to generate ticket"`, saves the `LLMCall` record, emits `event: saved`, and routes to `create_ticket_node`.

2. **Prompt Normalization & Retrieval:** Benign queries are sanitized via `parse_prompt()` and top chunks are retrieved from PostgreSQL via vector similarity search.

3. **Token Streaming:** Emits `event: token` containing delta text:

   ```text
   event: token
   data: {"text": "The company reported..."}
   ```
4. **Database Audit & Persistence:** Emits `event: saved` after committing the call to the `LLMCall` table:
   ```text
   event: saved
   data: {
     "message": "Response generated and saved successfully",
     "record_id": "c1f7b02e-...",
     "time_taken": 1.45,
     "input_tokens": 1250,
     "output_tokens": 85,
     "cost_usd": 0.000238
   }
   ```
5. **Human Approval Interrupt (when unanswered or flagged):** `create_ticket_node` pauses execution via `interrupt(...)` and emits `event: interrupt` with the persisted `thread_id`:
   ```text
   event: interrupt
   data: {
     "thread_id": "9b1deb4d-...",
     "question": "...",
     "reason": "Answer not found in provided context",
     "context": "..."
   }
   ```

**`/ask/resume` Request Body (Human Approval):**

```json
{
  "thread_id": "9b1deb4d-...",
  "action": "create"
}
```

*Allowed `action` values:* `"create"` or `"reject"`. Resumes the checkpointed thread and emits `event: ticket_action`:

```text
event: ticket_action
data: {
  "status": "created",
  "ticket_id": "bc71e70a-...",
  "resp_id": "c1f7b02e-...",
  "query": "...",
  "reason": "Answer not found in provided context",
  "description": "Answer not found in provided context"
}
```

### 6. Interactive Streaming Playground (`GET /page`)
Returns a responsive, browser-ready UI (`http://localhost:8000/page`) to test streaming queries, switch LLM providers, abort active requests in real-time, respond to human approval prompts (**Create** / **Reject** support tickets), submit thumbs-up/down feedback, and inspect request latency and database IDs.
### 7. Get Document Chunks (`GET /chunks/{id}`)
Retrieves all extracted chunks and metadata for a specific document ID.
```bash

curl -X GET "http://localhost:5000/chunks/<document_uuid>"

```

## 📊 Resume Extraction Evaluation (`scripts/eval_extract.py`)

Run the evaluation script from the `backend/` directory while the API server is running at `http://localhost:5000`.

### 1. Groq Evaluation Results

**Model:** Groq (LLM)

| Metric | Result |

|---|---:|

| Total Resumes | 20 |

| Valid Responses | 18 |

| Failed Responses | 2 |

| Correct Fields | 72 |

| Total Fields | 72 |

| **Field Accuracy** | **100.00%** |

| Total API Time | 72.73 seconds |

| Average API Time | 4.04 seconds |

| Total Execution Time | 138.02 seconds |

**Observation:**

- Achieved 100% field accuracy across all successfully evaluated fields.

- 2 responses failed during extraction.

- Faster API response time compared to the local Ollama model.

### 2. Ollama Evaluation Results

**Model:** Llama 3.2 (3B) – Local Model

| Metric | Result |

|---|---:|

| Total Resumes | 20 |

| Valid Responses | 20 |

| Failed Responses | 0 |

| Correct Fields | 71 |

| Total Fields | 80 |

| **Field Accuracy** | **88.75%** |

| Total API Time | 140.73 seconds |

| Average API Time | 9.35 seconds |

| Total Execution Time | 288.67 seconds |

**Observation:**

- Successfully processed all 20 resumes without any failed responses.

- Achieved 88.75% field accuracy.

- The smaller local model struggled with some complex resume extraction cases.

- Slower response time compared to Groq.

### 3. Model Comparison

| Metric | Groq | Ollama (Llama 3.2 3B) |

|---|---:|---:|

| Total Resumes | 20 | 20 |

| Valid Responses | 18 | 20 |

| Failed Responses | 2 | 0 |

| Correct Fields | 72 | 71 |

| Total Fields | 72 | 80 |

| Field Accuracy | **100.00%** | 88.75% |

| Average API Time | **4.04 sec** | 9.35 sec |

| Total Execution Time | **138.02 sec** | 288.67 sec |

### 4. Conclusion

- **Groq:** Delivered higher field accuracy and faster API responses, but encountered 2 failed responses.

- **Ollama:** Successfully processed all resumes without failures but had lower extraction accuracy and slower execution.

Groq performed better in terms of extraction accuracy and speed, whereas Ollama demonstrated better response reliability in this evaluation.

**Final Verdict:** Groq is the better choice for accurate and fast resume extraction based on these results. However, Ollama remains a useful option for offline processing and privacy-sensitive applications.

> **Note:** These results are based on a dataset of 20 resumes. Further evaluation with larger and more diverse datasets is recommended before drawing definitive conclusions.

```bash

uv run python scripts/eval_extract.py

```

- Loads test cases from `expected_outputs.json` and sends each file in `resumes/` to `POST /extract`.

- Compares extracted `name`, `email`, `phone`, and `skills` against expected outputs and logs mismatches, errors, and final field accuracy using Python `logging`.

## ⚡ Claude Prompt Caching (Quick Notes)

- **What it does:** Stores reusable prompt prefixes (system instructions, tool definitions, reference docs) in memory so Claude does not reprocess them on every request.

- **Faster & cheaper:** Cache hits cut latency (time-to-first-token) and give around a 90% input token discount (`0.1x` base input price or lower).

- **Write vs. read pricing:** Cache writes cost `1.25x` (5-minute default TTL) or `2.0x` (1-hour TTL) of base input price, so reuse from the 2nd request onward saves money.

- **How to enable:** Add `"cache_control": {"type": "ephemeral"}` breakpoints to static blocks in `system`, `tools`, or `messages` (requires minimum token length, typically 512+ tokens).

- **Order matters:** Caching matches exact prefixes from top to bottom—keep static instructions/tools first and dynamic user input at the very end.

- **Verify cache hits:** Check `response.usage` for `cache_read_input_tokens > 0` (hit) vs. `cache_creation_input_tokens > 0` (write).

## 💻 Example API Calls

### Upload a document using curl

```bash

curl -X POST "http://localhost:8000/documents" \

  -H "accept: application/json" \

  -F "file=@sample.txt"

```

### Upload a document using PowerShell

```powershell

Invoke-RestMethod `

  -Uri "http://localhost:8000/documents" `

  -Method Post `

  -Form @{ file = Get-Item ".\sample.txt" }

```

### List uploaded documents

```bash

curl -X GET "http://localhost:8000/documents" \

  -H "accept: application/json"

```

## 🚀 Assignment 9: Background Ingestion – PDF to pgvector

When a PDF or DOCX file is uploaded, it is automatically converted into searchable vector embeddings without blocking the client.

### Ingestion Workflow

1. **Save File**: The file is streamed to the `uploads/` directory (mounted as a Docker volume and ignored by git).

2. **Immediate 201 Response**: `POST /documents` returns HTTP `201 Created` with `status: "pending"` right away.

3. **Background Task**: FastAPI `BackgroundTasks` calls `process_document`:

   - Updates document status to `processing`.

   - Extracts text page by page (PyMuPDF for `.pdf`, Docling for `.docx`).

   - Splits text into chunks of ~800 characters with 100-character overlap, preserving `text`, `filename`, and `page_number`.

   - Generates 768-dimensional embeddings via local Ollama (`nomic-embed-text`).

   - Bulk inserts all chunks into PostgreSQL `chunk` table with `pgvector` (`session.add_all()`).

   - Sets document status to `ready`.

4. **Error Handling**: Corrupted or empty files update status to `failed` and log errors without crashing the API.

### Test Endpoints with curl

**Upload a PDF (returns 201 immediately):**

```bash

curl -X POST "http://localhost:5000/documents" \

  -F "file=@uploads/sample.pdf"

```

**List documents and check processing status:**

```bash

curl -X GET "http://localhost:5000/documents"

```

## 🔍 Semantic Search & Retrieval (`GET /search`)

Search over ingested documents using vector embeddings and cosine distance.

### Endpoint Details

- **Method:** `GET /search`

- **Query Parameters:**

  - `q` (string, required): Search query or question.

  - `k` (integer, optional, default: `5`): Maximum number of top matching chunks to retrieve.

### Example Request

```bash

curl -X GET "http://localhost:5000/search?q=What+is+photosynthesis&k=3" \

  -H "accept: application/json"

```

### Example Response

```json

[

  {

    "text": "Photosynthesis is the process used by plants to convert light energy into chemical energy...",

    "filename": "biology_notes.pdf",

    "page": 2,

    "score": 0.8842

  }

]

```

### Running Tests

```bash

# Run unit tests for vector retriever & search endpoint

uv run pytest test/test_retriever.py -v

# Run unit tests for ingestion, chunking, and error handling

uv run pytest test/test_ingestion.py -v

# Run database tests

uv run pytest test/test_db.py -v

```

## 📊 RAG Evaluation & Benchmarking (RAGAS)

The project includes an end-to-end evaluation suite powered by [RAGAS](https://github.com/explodinggradients/ragas) to benchmark retrieval accuracy and answer quality against a synthetic 12-page enterprise document (*Helios Meridian Technologies FY2025 Annual Technical & Operations Report*).

### 📐 Evaluation Metrics

| Metric | Target | Description |

|---|:---:|---|

| **Faithfulness** | Generator | Measures whether every claim in the generated answer is directly supported by the retrieved context chunks (zero hallucinations). |

| **Answer Relevancy** | Generator | Measures how directly and concisely the answer addresses the user question without omitting key facts or introducing irrelevant filler. |

| **Context Precision** | Retriever | Evaluates the ranking and signal-to-noise ratio of retrieved chunks, rewarding queries where the most relevant chunks are ranked at the top. |

| **Context Recall** | Retriever | Measures whether all essential facts present in the ground truth were successfully retrieved across the context chunks. |

### 🧪 Evaluation Pipeline Workflow

1. **Ground-Truth Question Bank (`rag_eval_questions.json` / `test_questions.json`):**

   - 25 carefully curated Q&A pairs covering direct facts, multi-hop reasoning, version compatibility matrices, performance benchmarks, and incident remediation logs.

2. **Automated Batch RAG Execution (`utils/rag_eval_generator.py`):**

   - Automatically executes vector retrieval (`search()`) and LLM generation (`generate()`) for each test question, outputting `rag_testes_questions.json` matching the RAGAS dataset schema:

   ```json

   {

     "question": "What was the total revenue of Helios Meridian Technologies in FY2025?",

     "answer": "Helios Meridian Technologies' total revenue in FY2025 was USD 202.2 million...",

     "contexts": [

       "1. Executive Summary: Helios Meridian Technologies closed fiscal year 2025...",

       "Table 1: Headline financial and operational metrics..."

     ],

     "ground_truth": "Total revenue in FY2025 was USD 202.2 million, representing an increase of 27.5%..."

   }

   ```

3. **Metric Calculation & Report Generation (`utils/ragas_eval.py`):**

   - Computes metric scores across all test queries and outputs [RAGAS.md](file:///D:/Training/AI%20Doc%20Assistant/RAGAS.md) featuring an executive summary and full question-by-question scoring table.

### 🏃 Running Evaluation Commands

```bash

# 1. Run batch RAG generation to produce answers and retrieved contexts

uv run python utils/rag_eval_generator.py --questions rag_eval_questions.json --output rag_testes_questions.json

# 2. Run RAGAS metric evaluation and generate the markdown report

uv run python utils/ragas_eval.py --input rag_testes_questions.json --output RAGAS.md

```

You can view the full evaluation results and question-by-question scoring in [RAGAS.md](file:///D:/Training/AI%20Doc%20Assistant/RAGAS.md).

## 👍 User Feedback API (`/feedback`)

Collect, track, and evaluate user satisfaction on RAG-generated answers.

### Endpoints

#### 1. Submit Feedback
- **Method:** `POST /feedback`
- **Status Code:** `201 Created`
- **Request Body:**
  ```json
  {
    "id": "e8a93940-1e5b-4357-9db0-fb1604a3ad63",
    "rating": "Thumbs_up",
    "comment": "Accurate figures and proper page citations."
  }
  ```
- **Response Body:**
  ```json
  {
    "id": "764b8bb2-f8b1-4f36-a18a-5e4d29f12345",
    "msg": "Feedback saved successfully"
  }
  ```

#### 2. Get All Feedback
- **Method:** `GET /feedback` (or `GET /feedbacks`)
- **Status Code:** `200 OK`
- **Response Body:**
  ```json
  [
    {
      "id": "764b8bb2-f8b1-4f36-a18a-5e4d29f12345",
      "record_id": "e8a93940-1e5b-4357-9db0-fb1604a3ad63",
      "rating": "Thumbs_up",
      "comment": "Accurate figures and proper page citations."
    }
  ]
  ```

## 🎫 Support Ticket & Escalation API (`/ticket`)

When an answer cannot be determined from the indexed documents or when an adversarial query is detected, the LangGraph workflow pauses for human approval (`create` or `reject`) before saving a support ticket in PostgreSQL linked to the originating LLM call record (`llm_calls.id`).

### Ticket Creation Workflow (LangGraph HITL)
1. **Initial Call (`answer_node`):** Creates an initial `LLMCall` record (`response_id`) in PostgreSQL.
2. **Security Check (`ML/predict.py`):** If classified as malicious, skips the LLM, streams `"I don't know. Are you willing to generate ticket"`, saves the `LLMCall` record, and routes to `create_ticket_node` with reason `"Query flagged by security classification"`.
3. **RAG Retrieval & Generation:** If benign, retrieves context chunks and streams the LLM response. If `"i don't know"` is returned or output is empty, routes to `create_ticket_node` with reason `"Answer not found in provided context"`.
4. **Human Approval Interrupt (`create_ticket_node`):** Pauses execution with `interrupt(...)` and streams `event: interrupt` containing `thread_id`, `question`, `reason`, and `context`.
5. **Resume (`POST /ask/resume`):** Resumes the PostgreSQL-checkpointed thread via `Command(resume={"action": action})`:
   - **`action: "create"`:** Calls `save_ticket` (idempotent per `resp_id`) and streams `event: ticket_action` with `status: "created"` and `ticket_id`.
   - **`action: "reject"`:** Skips ticket creation and streams `event: ticket_action` with `status: "rejected"`.

### Endpoints

#### 1. Get All Tickets
- **Method:** `GET /ticket` (or `GET /tickets`)
- **Status Code:** `200 OK`
- **Response Body:**
  ```json
  [
    {
      "id": "bc71e70a-8937-402f-876e-a161dca9cef6",
      "resp_id": "07d020e0-a8e5-4315-b47e-ab5c1b4fc77f",
      "query": "What is the quantum state of X?",
      "description": "The provided document context does not contain information about the quantum state of X.",
      "status": "pending",
      "created_at": "2026-11-25T04:21:25.000Z",
      "updated_at": "2026-11-25T04:21:25.000Z"
    }
  ]
  ```



## 🔌 MCP Server (`mcp_server.py`)

The backend provides a Model Context Protocol (MCP) server built with `FastMCP` (`AI-DOC_ASSISTANT_MCP`) so external AI assistants and MCP clients can search indexed documents directly.

### Exposed Tool
- **`search_tool(q: str, k: int = 5)`**: Searches relevant document chunks via `utils.retriever.search(q, k)` and returns ranked chunk dictionaries (`text`, `filename`, `page`, `score`).

### Running the MCP Server (`stdio` transport)
From the `backend/` directory:

```bash
uv run python mcp_server.py
```

Or inspect/test interactively with the MCP CLI:

```bash
uv run mcp dev mcp_server.py
```

## 📦 Managing Dependencies with uv

| Action | Command |

|---|---|

| Install dependencies | `uv sync` |

| Install all dependency groups | `uv sync --all-groups` |

| Apply database migrations | `uv run alembic upgrade head` |

| Create database migration | `uv run alembic revision --autogenerate -m "<msg>"` |

| Add a production dependency | `uv add <package_name>` |

| Add a development dependency | `uv add --dev <package_name>` |

| Remove a dependency | `uv remove <package_name>` |

| Update the lockfile | `uv lock` |

| Upgrade dependencies | `uv lock --upgrade` |

| Run a Python command | `uv run python <file.py>` |

| Run RAG test dataset generation | `uv run python utils/rag_eval_generator.py` |

| Run RAGAS evaluation benchmark | `uv run python utils/ragas_eval.py` |

| Run ingestion tests | `uv run pytest test/test_ingestion.py -v` |

| Run feedback tests | `uv run pytest test/test_feedback.py -v` |
| Run MCP server tests | `uv run pytest test/test_mcp.py -v` |
| Run MCP server (`stdio`) | `uv run python mcp_server.py` |
| Run all tests | `uv run pytest -v` |

## 🔄 Git Workflow & Pull Request

Before submitting:

1. Implement SQLModel and PostgreSQL pgvector integration.

2. Verify Dockerfile, `docker-compose.yml`, and `uploads/` volume mounting.

3. Verify that `docker compose up --build` starts the application, database, and Ollama model downloads.

4. Verify migrations apply cleanly with `uv run alembic upgrade head`.

5. Run the test suite: `uv run pytest test/test_ingestion.py -v`.

6. Push changes to the feature branch and open a pull request.

Never commit actual database passwords or other secrets.

## 🗺️ Roadmap

- [x] PostgreSQL integration with SQLModel.

- [x] Document metadata persistence.

- [x] Dockerfile and Docker Compose configuration.

- [x] Persistent PostgreSQL storage using a named volume.

- [x] Database migrations with Alembic (`uv run alembic upgrade head`).

- [x] PDF and DOCX text extraction (PyMuPDF & Docling).

- [x] Document chunking preserving page numbers and filenames.

- [x] Vector embedding generation with Ollama (`nomic-embed-text`).

- [x] Vector database integration with PostgreSQL `pgvector` (`Chunk` table).

- [x] Asynchronous background ingestion with FastAPI `BackgroundTasks`.

- [x] Vector similarity search and retriever endpoint (`GET /search`).

- [x] Streaming Retrieval-Augmented Generation (RAG) endpoint (`POST /ask`).

- [x] Interactive Browser Playground (`GET /page`).

- [x] Multi-layered security defense (ML jailbreak classifier + prompt parser).

- [x] LLM call logging, latency measurement, and dollar cost tracking.

- [x] RAGAS evaluation dataset with 25 grounded test cases (`rag_eval_questions.json`).

- [x] End-to-end evaluation pipeline with context & answer generation (`rag_eval_generator.py`).

- [x] Automated RAGAS evaluation across Faithfulness, Answer Relevancy, Context Precision, and Context Recall (`ragas_eval.py`).

- [x] Executive evaluation report & markdown table output (`RAGAS.md`).
- [x] User feedback collection & API endpoints (`POST /feedback` & `GET /feedback`).
- [x] In-browser thumbs up/down voting in playground (`GET /page`).
- [x] Automated unit and integration test suite for feedback (`test/test_feedback.py`).
- [x] Stateful LangGraph workflow (`utils/graph.py`) with PostgreSQL checkpointing (`app.state.graph`).
- [x] Human-in-the-loop ticket approval (`Create` / `Reject`) in `/page` and `POST /ask/resume` (`test/test_graph_hitl.py`, `test/test_ticket_workflow.py`).
- [x] Model Context Protocol (MCP) server exposing `search_tool` (`mcp_server.py`, `test/test_mcp.py`).

- [ ] Authentication and authorization.

- [ ] Production deployment.

## 📄 License

Add your project's chosen license here if applicable.

