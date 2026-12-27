```powershell
# 1. Pull local Ollama models (first time only, requires internet)
ollama pull gemma3:4b
ollama pull paraphrase-multilingual:latest

# 2. Warm up model
ollama run gemma3:4b "" --keepalive 30m
ollama ps

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment file and set API_KEY (min 16 chars)
cp .env.example .env

# 5. Start Private AI Server (Terminal 1)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 6. Ingest documents into SQLite Hybrid RAG store (Terminal 2)
curl.exe -X POST http://127.0.0.1:8000/v1/ingest -H "X-API-Key: <API_KEY>"

# 7. Run 15-question QA suite -> tests/qa_results.json
python scripts/run_qa.py

# 8. Start mock receiver API (Terminal 3)
python data/api_tiruan.py

# 9. Calculate indikator.csv and submit idempotently (Terminal 2)
python scripts/submit_indicators.py
```
