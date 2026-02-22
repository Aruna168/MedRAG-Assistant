A multi-domain medical RAG chatbot using Mistral-7B.

## Quickstart

1) Install dependencies

```bash
pip install -r requirements.txt
```

2) Build vector index (one-time or whenever PDFs change)

```bash
python build_index.py
```

3) Run the backend (FastAPI on :8000)

```bash
uvicorn app.main:app --reload --port 8000
```

4) Run the frontend (Vite dev server)

```bash
cd frontend
npm install
npm run dev
```

## Ollama (optional local LLM)

If you prefer a local LLM runner, start Ollama and pull Mistral:

```bash
./scripts/run_ollama.sh
# or manually:
ollama run mistral
```

## Expose Backend via ngrok

To expose your local FastAPI backend at port 8000 to the internet:

```bash
./scripts/expose_ngrok.sh
# prints: Public URL: https://<random>.ngrok-free.app
```

The hackathon evaluator can call the API like:

```bash
curl -X POST "https://<random>.ngrok-free.app/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are symptoms of heart failure?",
    "top_k": 5,
    "domain": "cardiology"
  }'
```

## Frontend -> Backend Request

The frontend sends:

```ts
await axios.post('http://localhost:8000/query', {
  query,
  top_k: 5,
  domain,
})
```

Response shape:

```json
{
  "answer": "... final answer text ...",
  "sources": [
    "cardiology/CardiologyBook.pdf#12-15",
    "cardiology/AnotherSource.pdf#2-3"
  ]
}
```

## Scripts

- `scripts/start_backend.sh`: Start FastAPI on port 8000
- `scripts/start_frontend.sh`: Start Vite dev server on port 5173
- `scripts/expose_ngrok.sh`: Start ngrok and print the public URL
- `scripts/run_ollama.sh`: Run Ollama with `mistral`
<img width="1912" height="723" alt="Screenshot 2026-02-22 140301" src="https://github.com/user-attachments/assets/61477e68-1dc1-425f-b9e4-8d1841375a7e" />

<img width="1195" height="876" alt="image" src="https://github.com/user-attachments/assets/b6d7b6da-ed4c-464d-837b-e223b7615ef6" />

