```powershell
# 1. Warm up local Ollama models
ollama run gemma3:4b "" --keepalive 30m
ollama ps

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment file and set API_KEY (min 16 chars)
cp .env.example .env

# 4. Start Private AI Server (Terminal 1)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 5. Ingest documents into SQLite Hybrid RAG store (Terminal 2)
curl.exe -X POST http://127.0.0.1:8000/v1/ingest -H "X-API-Key: <API_KEY>"

# 6. Run 15-question QA suite -> tests/qa_results.json
python scripts/run_qa.py

# 7. Start mock receiver API (Terminal 3)
python "Task Details\data\api_tiruan.py"

# 8. Calculate indikator.csv and submit idempotently (Terminal 2)
python scripts/submit_indicators.py
```
