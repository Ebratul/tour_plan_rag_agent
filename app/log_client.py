"""Send errors to the backend Log table so they show up on the admin Logs page."""
import logging
import threading
import traceback

from . import backend_client

logger = logging.getLogger("rag_agent")


def remote_log(level: str, message: str, exc: BaseException | None = None, **context: object) -> None:
    payload = {"level": level, "message": message[:2000], "source": "rag_agent", "context": context or None}
    if exc is not None:
        payload["stack"] = "".join(traceback.format_exception(exc))[-8000:]
    payload = {k: v for k, v in payload.items() if v is not None}

    def send() -> None:
        try:
            backend_client.post("/internal/logs", payload)
        except Exception:  # never let logging break a request
            logger.warning("could not send log to backend: %s", message)

    threading.Thread(target=send, daemon=True).start()
    getattr(logger, level.lower(), logger.info)(message)
