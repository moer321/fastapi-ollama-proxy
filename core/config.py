import os


def get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


OLLAMA_BASE_URL = get_env("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
API_BEARER_TOKEN = get_env("API_BEARER_TOKEN", "asdfghjkl")
REQUEST_TIMEOUT = int(get_env("REQUEST_TIMEOUT", "300"))

if not API_BEARER_TOKEN:
    raise RuntimeError("API_BEARER_TOKEN is required and cannot be empty.")
