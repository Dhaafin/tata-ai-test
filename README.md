# Private AI Server

Local-only FastAPI + Ollama server for a consulting office: API-key LLM gateway, Hybrid RRF RAG document assistant, and deterministic CSV indicator pipeline.

## Run

Requirements: Python 3.11+ and local [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:3b
ollama pull paraphrase-multilingual

python -m venv .venv
.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env      # Linux/macOS: cp .env.example .env

uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Web UI: `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`
- Default dev API key (`.env`): `tata-dev-key-2026`

## Docker (optional)

```bash
docker build -t private-ai-server .
docker run --rm -p 8000:8000 -e OLLAMA_HOST=http://host.docker.internal:11434 private-ai-server
```

## Endpoints

All `/api/v1/*` routes except `/health` require `X-API-Key` (or `Authorization: Bearer <key>`).

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Readiness, local-only flag, corpus counts |
| `POST` | `/api/v1/llm/chat` | Local LLM proxy with latency/tok/s metrics |
| `GET` | `/api/v1/llm/models` | Installed and loaded Ollama models |
| `POST` | `/api/v1/assistant/ask` | Grounded RAG answer with citations |
| `GET` | `/api/v1/assistant/documents` | Corpus lifecycle (`active`/`revoked`) and blocked injections |
| `POST` | `/api/v1/assistant/reload` | Force re-index `data/dokumen/` |
| `GET` | `/api/v1/indicators` | Deterministic calculation of `data/indikator.csv` (no LLM) |
| `POST` | `/api/v1/indicators/sync` | Idempotent POST with retry backoff to `MOCK_API_URL` |

## Verify Mock API Sync

```bash
python data/api_tiruan.py
curl -X POST http://127.0.0.1:8000/api/v1/indicators/sync -H "X-API-Key: tata-dev-key-2026"
```

Call `/sync` twice to confirm `stored_count` stays `5` (zero duplicates).

Test missing key rejection (`401`):

```bash
curl -i -X POST http://127.0.0.1:8000/api/v1/llm/chat -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
```

## Notes

- **Fixtures:** `data/` holds the original Indonesian evaluation fixtures; `publisher.py` maps internal English fields back to the mock API schema (`kode`, `status`, `capaian`, `sumber`).
- **Not built yet:** dedicated vector DB (uses local `.cache/embeddings.json`), per-key rate limiting, and non-regex policy rule parsing.
- **AI tools used:** AI coding assistant helped with brainstorming, boilerplate, refactoring, and documentation.
