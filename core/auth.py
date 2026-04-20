from fastapi import Header, HTTPException, status

from core.config import API_BEARER_TOKEN


def verify_bearer_token(authorization: str | None = Header(default=None)) -> None:
    expected = f"Bearer {API_BEARER_TOKEN}"
    if authorization != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
        )
