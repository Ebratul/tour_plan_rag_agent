import logging
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import agent
from .config import get_settings
from .ingest import rebuild_index
from .llm import NotConfigured
from .log_client import remote_log
from .runtime_config import get_config
from .vectorstore import retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="TourPlan BD RAG agent", version="1.0.0")
started = time.time()


def require_internal_key(x_internal_key: str = Header(default="")) -> None:
    if x_internal_key != get_settings().internal_api_key:
        raise HTTPException(status_code=401, detail="Invalid internal key")


class ChatUser(BaseModel):
    id: str
    name: str
    role: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    session_id: str = Field(min_length=6, max_length=80)
    locale: str = "en"
    user: ChatUser | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    remote_log("ERROR", f"{request.method} {request.url.path}: {exc}", exc=exc)
    return JSONResponse(status_code=500, content={"detail": "The assistant hit an error. It has been logged."})


@app.get("/health")
def health() -> dict:
    info: dict = {"status": "ok", "uptime": round(time.time() - started)}
    try:
        cfg = get_config()
        info.update(model=cfg.chat_model, embedding=f"{cfg.embedding_provider}:{cfg.embedding_model}", configured=bool(cfg.api_key), enabled=cfg.enabled, langsmith=cfg.langsmith_tracing)
    except Exception as exc:
        info.update(status="degraded", backend=str(exc))
    return info


@app.post("/chat", dependencies=[Depends(require_internal_key)])
def chat(body: ChatRequest) -> dict:
    cfg = get_config()
    if not cfg.enabled:
        raise HTTPException(status_code=503, detail="The assistant is turned off")
    try:
        return agent.chat(body.message, body.session_id, body.locale, body.user.model_dump() if body.user else None)
    except NotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        remote_log("ERROR", f"chat failed with model {cfg.chat_model}: {exc}", exc=exc, session=body.session_id)
        raise HTTPException(status_code=502, detail="The AI provider did not answer. Check the model name and API key in Admin > Settings.") from exc


@app.post("/ingest", dependencies=[Depends(require_internal_key)])
def ingest() -> dict:
    try:
        result = rebuild_index()
    except Exception as exc:
        remote_log("ERROR", f"knowledge reindex failed: {exc}", exc=exc)
        raise HTTPException(status_code=502, detail=f"Reindex failed: {exc}") from exc
    remote_log("INFO", f"knowledge reindexed: {result['chunks']} chunks from {result['documents']} documents")
    return result


@app.post("/retrieve", dependencies=[Depends(require_internal_key)])
def retrieve_debug(body: RetrieveRequest) -> dict:
    return {"results": retrieve(get_config(), body.query, body.k)}
