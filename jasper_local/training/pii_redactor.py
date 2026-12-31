"""Redactor automático de PII y secretos antes de guardar logs de entrenamiento."""
from __future__ import annotations

import re
from typing import Any

_REDACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Bloques de claves privadas PEM
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Tokens de proveedores comunes (OpenAI, GitHub, Google, AWS, Slack)
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"), "[REDACTED_GH_PAT]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{16,}\b"), "[REDACTED_SLACK_TOKEN]"),
    # JWTs
    (
        re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
        "[REDACTED_JWT]",
    ),
    # Cabeceras Authorization Bearer / Basic
    (
        re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic)\s+)[^\s\"']+"),
        r"\1[REDACTED_TOKEN]",
    ),
    # Variables env con secretos
    (
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PWD)[A-Z0-9_]*\s*[=:]\s*[\"']?)([^\s\"'\n,;]{6,})"
        ),
        r"\1[REDACTED_SECRET]",
    ),
    # Credenciales en URLs (user:pass@host)
    (
        re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@"),
        r"\1[REDACTED_USER]:[REDACTED_PASS]@",
    ),
    # Rutas de usuario Windows y Linux
    (re.compile(r"(?i)([A-Z]:\\Users\\)([^\\/:*?\"<>|\r\n]+)"), r"\1<USER>"),
    (re.compile(r"(/home/)([^/\s]+)"), r"\1<USER>"),
]

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def redact_text(text: str, redact_emails: bool = True) -> str:
    """Reemplaza secretos, tokens y rutas personales en una cadena de texto."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _REDACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    if redact_emails:
        cleaned = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
    return cleaned


def redact_obj(value: Any, redact_emails: bool = True) -> Any:
    """Redacta recursivamente cadenas dentro de dicts, listas y tuplas."""
    if isinstance(value, str):
        return redact_text(value, redact_emails=redact_emails)
    if isinstance(value, list):
        return [redact_obj(item, redact_emails=redact_emails) for item in value]
    if isinstance(value, dict):
        return {k: redact_obj(v, redact_emails=redact_emails) for k, v in value.items()}
    return value
