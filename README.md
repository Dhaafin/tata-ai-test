```powershell
# 1. Start Ollama model
ollama run gemma3:4b "" --keepalive 30m

# 2. Check loaded model
ollama ps

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment file
cp .env.example .env

# 5. Start server
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
