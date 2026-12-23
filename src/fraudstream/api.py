"""HTTP scoring endpoint. It shares the engine, and so the saved decisions, with the stream."""

import hmac
import time
from collections.abc import Awaitable, Callable
from typing import Annotated

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraudstream import logs, metrics
from fraudstream.config import ApiSettings
from fraudstream.engine import DecisionEngine
from fraudstream.schemas import Decision, Transaction
from fraudstream.store import StoreUnavailableError

MAX_BODY_BYTES = 8 * 1024


class BodyLimit:
    """Counts the bytes that really arrive, so a missing or false Content-Length does not help."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_BODY_BYTES:
                raise HTTPException(413, "request body too large")
            return message

        await self._app(scope, limited if scope["type"] == "http" else receive, send)


async def _measure(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    started = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")  # never the raw path: unlimited label values
    metrics.HTTP_REQUESTS.labels(path, str(response.status_code)).inc()
    metrics.HTTP_SECONDS.labels(path).observe(time.perf_counter() - started)
    return response


async def _invalid(_: Request, error: Exception) -> JSONResponse:
    """The default handler echoes the rejected input, which may be card data."""
    details = error.errors() if isinstance(error, RequestValidationError) else []
    safe = [{"field": list(d["loc"]), "error": d["type"]} for d in details]
    return JSONResponse({"detail": safe}, status_code=422)


def create_app(engine: DecisionEngine, api_key: str) -> FastAPI:
    app = FastAPI(title="Fraud scoring", version="1")
    app.add_middleware(BodyLimit)
    app.middleware("http")(_measure)
    app.add_exception_handler(RequestValidationError, _invalid)
    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(given: Annotated[str | None, Depends(header)]) -> None:
        if not hmac.compare_digest((given or "").encode(), api_key.encode()):
            raise HTTPException(401, "missing or wrong API key")

    @app.post("/v1/decisions", dependencies=[Depends(require_key)])
    def decide(txn: Transaction) -> Decision:
        return engine.decide([txn])[0]

    @app.get("/healthz")
    def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/readyz")
    def readyz() -> dict[str, bool]:
        """Still ready without Redis: a model-only answer is better than no answer."""
        try:
            engine.store.ping()
        except StoreUnavailableError:
            return {"ready": True, "degraded": True}
        return {"ready": True, "degraded": False}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def main() -> None:
    settings = ApiSettings()
    logs.configure(settings.log_level)
    app = create_app(settings.build_engine(), settings.api_key.get_secret_value())
    uvicorn.run(
        app,
        host="0.0.0.0",  # noqa: S104 - inside a container; compose publishes it on localhost only
        port=settings.port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
