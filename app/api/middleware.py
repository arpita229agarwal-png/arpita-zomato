"""Per-request plumbing (architecture.md §10.2, §10.3; edge cases P4-06, P4-08).

`RequestContextMiddleware` is plain ASGI (not Starlette's BaseHTTPMiddleware)
so it sees every response, including errors, and adds no task overhead. For each
HTTP request it:

- assigns a request ID (reuses a well-formed incoming `X-Request-ID`), stores it
  in `request.state.request_id` and returns it in the `X-Request-ID` header;
- rejects bodies over `max_body_bytes` with 413, whether or not the client sent
  a Content-Length;
- turns any unhandled exception into a generic 500 carrying the request ID, with
  the traceback only in the logs;
- logs one structured access line: method, path, status, duration (and the
  request ID, which is attached to every log line of the request).
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.logging_config import request_id_var

log = logging.getLogger("app.access")

REQUEST_ID_HEADER = "x-request-id"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def error_body(code: str, message: str, request_id: str | None, **extra: Any) -> dict[str, Any]:
    """The one error shape every endpoint uses."""
    return {"code": code, "message": message, **extra, "request_id": request_id}


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        incoming = headers.get(REQUEST_ID_HEADER, "")
        request_id = incoming if _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)  # tags every log line of this request

        start = time.perf_counter()
        status = 500
        started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, started
            if message["type"] == "http.response.start":
                started = True
                status = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [
                    *message["headers"],
                    (REQUEST_ID_HEADER.encode(), request_id.encode()),
                ]
            await send(message)

        try:
            declared = headers.get("content-length")
            if declared is not None and declared.isdigit() and int(declared) > self.max_body_bytes:
                await self._send_json(send_wrapper, 413, self._too_large(request_id))
                return
            await self.app(scope, self._limited(receive), send_wrapper)
        except Exception:
            log.exception("unhandled error", extra={"method": scope["method"], "path": scope["path"]})
            if not started:
                body = error_body("internal_error", "Something went wrong on our side. Please try again.", request_id)
                await self._send_json(send_wrapper, 500, body)
        finally:
            log.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "duration_ms": int((time.perf_counter() - start) * 1000),
                },
            )
            request_id_var.reset(token)

    def _limited(self, receive: Receive) -> Receive:
        """Count body bytes as they arrive (covers chunked uploads with no Content-Length)."""
        received = 0
        limit = self.max_body_bytes

        async def wrapped() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # HTTPException passes through FastAPI's body parsing unchanged,
                    # so the client gets 413, not a generic 400.
                    raise HTTPException(413, f"Request body is larger than {limit} bytes.")
            return message

        return wrapped

    def _too_large(self, request_id: str) -> dict[str, Any]:
        return error_body("payload_too_large", f"Request body is larger than {self.max_body_bytes} bytes.", request_id)

    @staticmethod
    async def _send_json(send: Send, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(payload)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})
