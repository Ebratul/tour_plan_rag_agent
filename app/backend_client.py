"""HTTP client for the TourPlan backend (internal + public endpoints)."""
from typing import Any

import httpx

from .config import get_settings


class BackendError(RuntimeError):
    pass


def _client() -> httpx.Client:
    s = get_settings()
    return httpx.Client(base_url=f"{s.backend_url}/api/v1", timeout=20, headers={"x-internal-key": s.internal_api_key})


def get(path: str, params: dict[str, Any] | None = None) -> Any:
    clean = {k: v for k, v in (params or {}).items() if v not in (None, "")}
    with _client() as c:
        r = c.get(path, params=clean)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code >= 400:
        raise BackendError(body.get("message") or f"backend returned {r.status_code}")
    return body


def post(path: str, json: dict[str, Any]) -> Any:
    with _client() as c:
        r = c.post(path, json=json)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code >= 400:
        raise BackendError(body.get("message") or f"backend returned {r.status_code}")
    return body
