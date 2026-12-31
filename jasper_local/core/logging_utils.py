"""Utilidades de logging estructurado y métricas de turno para J.A.S.P.E.R."""
from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


class _JsonLogFormatter(logging.Formatter):
    """Formateador JSON compacto para trazabilidad estructurada."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "jasper_extra", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _TextLogFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )


def setup_logging(level: str = "INFO", json_format: bool = False) -> logging.Logger:
    """Configura el logger raíz `jasper` de forma idempotente."""
    logger = logging.getLogger("jasper")
    target_level = getattr(logging, (level or "INFO").upper(), logging.INFO)
    logger.setLevel(target_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonLogFormatter() if json_format else _TextLogFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    else:
        for handler in logger.handlers:
            handler.setFormatter(_JsonLogFormatter() if json_format else _TextLogFormatter())

    return logger


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger hijo bajo el espacio de nombres `jasper.*`."""
    return logging.getLogger(f"jasper.{name}")


@dataclass
class TurnMetrics:
    """Métricas de rendimiento de un turno completo de inferencia."""

    model: str = ""
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    tokens_per_sec: float = 0.0
    tool_calls_count: int = 0
    rounds: int = 0
    had_image: bool = False
    voice_mode: bool = False

    def finalize_speed(self) -> None:
        if self.eval_tokens > 0 and self.total_ms > 0:
            self.tokens_per_sec = round(self.eval_tokens / (self.total_ms / 1000.0), 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
