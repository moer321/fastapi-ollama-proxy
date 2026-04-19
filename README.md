# Ollama FastAPI Proxy

This service wraps a local Ollama instance with a small FastAPI API that can be called from a remote server.

## Endpoints

- `GET /health`
- `POST /api/llm/generate`
- `POST /api/llm/chat`

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set environment variables. On PowerShell:

```powershell
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:API_BEARER_TOKEN="your-secret-token"
$env:REQUEST_TIMEOUT="300"
```

4. Start the API:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Example Requests

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Generate:

```bash
curl http://127.0.0.1:8000/api/llm/generate \
  -H "Authorization: Bearer your-secret-token" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"llama3\",\"prompt\":\"你好\",\"stream\":false}"
```

Chat:

```bash
curl http://127.0.0.1:8000/api/llm/chat \
  -H "Authorization: Bearer your-secret-token" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"llama3\",\"messages\":[{\"role\":\"user\",\"content\":\"介绍一下 FastAPI\"}],\"stream\":false}"
```

## Notes

- Leave `API_BEARER_TOKEN` empty only for trusted local testing.
- The remote server must be able to reach this machine on port `8000`.
- Ollama itself can remain bound to `127.0.0.1:11434`; only FastAPI needs remote exposure.
