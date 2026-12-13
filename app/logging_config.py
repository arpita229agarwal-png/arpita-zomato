"""Structured logging (architecture.md §10.3; edge cases P5-30, P5-31, P5-34, P5-35).

LOG_FORMAT=json (default) writes one JSON object per line:

    {"ts": "...", "level": "INFO", "logger": "app.api.routes", "msg": "recommendation",
     "request_id": "...", "llm_used": true, "prompt_tokens": 3736, ...}

LOG_FORMAT=text writes the same fields as readable `key=value` pairs for local work.

Fields come from `extra={...}` on the log call. The current request's ID is added
to every record, including records from the services and the LLM client, through
a context variable that the request middleware sets.

Secrets: values that look like API keys (gsk_...) are masked in every record, as
a last line of defence. The code itself never logs keys or the user's free text.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_STANDARD_ATTRS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime", "taskName"}
_SECRET = re.compile(r"\bgsk_[A-Za-z0-9]{8,}")


def mask_secrets(text: str) -> str:
    return _SECRET.sub("gsk_***", text)


def _fields(record: logging.LogRecord) -> dict[str, Any]:
    fields = {k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRS and not k.startswith("_")}
    rid = request_id_var.get()
    if rid and "request_id" not in fields:
        fields["request_id"] = rid
    return fields


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            **_fields(record),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return mask_secrets(json.dumps(entry, ensure_ascii=False, default=str))


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        extras = " ".join(f"{k}={v}" for k, v in _fields(record).items())
        line = f"{ts} {record.levelname} {record.name}: {record.getMessage()}" + (f" | {extras}" if extras else "")
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return mask_secrets(line)


_HANDLER_NAME = "app-structured"


def setup_logging(level: str = "INFO", fmt: str = "json") -> None:
    """Send `app.*` logs to stderr in the chosen format. Safe to call more than once."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    for handler in list(app_logger.handlers):
        if handler.get_name() == _HANDLER_NAME:
            app_logger.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    app_logger.addHandler(handler)
    app_logger.propagate = False  # don't print twice through the root logger
    # The Groq SDK and httpx log request URLs at INFO; keep them quiet.
    for name in ("groq", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
