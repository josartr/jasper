"""Redactor automático de PII y secretos consciente del contexto (tool_calls-safe)."""
from __future__ import annotations

import re
from typing import Any

_EXAMPLE_EMAIL_DOMAINS = (
    ".local",
    ".example",
    "example.com",
    "example.org",
    "ejemplo.com",
    "ejemplo.local",
)

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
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
    # Cabeceras Authorization Bearer / Basic (evita re-redactar placeholders existentes)
    (
        re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic)\s+)(?!\[REDACTED)[^\s\"']+"),
        r"\1[REDACTED_TOKEN]",
    ),
    # Variables env con secretos reales:
    # - Evita falsos positivos en `max_tokens=...`, `prompt_tokens=...`, `num_tokens=...`, `completion_tokens=...`
    # - Evita falsos positivos en `pwd=/workspace` (solo redacta `*_PWD=...`, no `pwd=` aislado)
    # - Evita re-redactar valores que ya son `[REDACTED_...]`
    (
        re.compile(
            r"(?i)\b("
            r"(?:[A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|PASSWD|ACCESS_TOKEN|AUTH_TOKEN|REFRESH_TOKEN)[A-Z0-9_]*)"
            r"|(?:[A-Z0-9_]+_PWD)"
            r"|(?:(?<!MAX_)(?<!PROMPT_)(?<!COMPLETION_)(?<!NUM_)(?<!EVAL_)TOKEN)"
            r"|(?:(?<!MAX_)(?<!PROMPT_)(?<!COMPLETION_)(?<!NUM_)(?<!EVAL_)(?:JASPER|HA|HOME_ASSISTANT|HF|OPENAI|GITHUB|SLACK|AWS)_[A-Z0-9_]*TOKEN)"
            r")\s*([=:]\s*[\"']?)(?!\[REDACTED)(?!/)([^\s\"'\n,;]{6,})"
        ),
        r"\1\2[REDACTED_SECRET]",
    ),
    # Credenciales en URLs (user:pass@host)
    (
        re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@"),
        r"\1[REDACTED_USER]:[REDACTED_PASS]@",
    ),
]

_PATH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Rutas personales de usuario Windows y Linux
    (re.compile(r"(?i)([A-Z]:\\Users\\)([^\\/:*?\"<>|\r\n]+)"), r"\1<USER>"),
    (re.compile(r"(/home/)([^/\s]+)"), r"\1<USER>"),
]

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")


def _is_example_email_domain(domain: str) -> bool:
    low = (domain or "").strip().lower()
    return any(low == d or low.endswith(d if d.startswith(".") else f".{d}") for d in _EXAMPLE_EMAIL_DOMAINS)


def redact_text(
    text: str,
    redact_emails: bool = True,
    *,
    redact_paths: bool = True,
    preserve_example_domains: bool = False,
    email_replacement: str = "[REDACTED_EMAIL]",
) -> str:
    """Reemplaza secretos, tokens, correos y (opcionalmente) rutas personales."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    if redact_paths:
        for pattern, replacement in _PATH_PATTERNS:
            cleaned = pattern.sub(replacement, cleaned)
    if redact_emails:
        def _sub_email(match: re.Match[str]) -> str:
            domain = match.group(1)
            if preserve_example_domains and _is_example_email_domain(domain):
                return match.group(0)
            return email_replacement

        cleaned = _EMAIL_PATTERN.sub(_sub_email, cleaned)
    return cleaned


def _redact_tool_arguments(value: Any, *, preserve_example_domains: bool = False) -> Any:
    """En argumentos de tool_calls redacta secretos y correos reales sin romper rutas ni comandos."""
    if isinstance(value, str):
        return redact_text(
            value,
            redact_emails=True,
            redact_paths=False,
            preserve_example_domains=preserve_example_domains,
            email_replacement="contacto@ejemplo.local",
        )
    if isinstance(value, list):
        return [_redact_tool_arguments(item, preserve_example_domains=preserve_example_domains) for item in value]
    if isinstance(value, dict):
        return {
            k: _redact_tool_arguments(v, preserve_example_domains=preserve_example_domains)
            for k, v in value.items()
        }
    return value


def _redact_tool_call_entry(entry: Any, *, preserve_example_domains: bool = False) -> Any:
    if not isinstance(entry, dict):
        return entry
    out: dict[str, Any] = {}
    for k, v in entry.items():
        if k == "function" and isinstance(v, dict):
            fn_out: dict[str, Any] = {}
            for fk, fv in v.items():
                if fk == "arguments":
                    fn_out[fk] = _redact_tool_arguments(fv, preserve_example_domains=preserve_example_domains)
                else:
                    fn_out[fk] = fv
            out[k] = fn_out
        else:
            out[k] = redact_obj(v, preserve_tool_args=False, preserve_example_domains=preserve_example_domains)
    return out


def redact_obj(
    value: Any,
    redact_emails: bool = True,
    *,
    preserve_tool_args: bool = True,
    preserve_example_domains: bool = False,
) -> Any:
    """Redacta recursivamente dicts/listas protegiendo rutas/comandos dentro de tool_calls."""
    if isinstance(value, str):
        return redact_text(
            value,
            redact_emails=redact_emails,
            redact_paths=True,
            preserve_example_domains=preserve_example_domains,
        )
    if isinstance(value, list):
        return [
            redact_obj(
                item,
                redact_emails=redact_emails,
                preserve_tool_args=preserve_tool_args,
                preserve_example_domains=preserve_example_domains,
            )
            for item in value
        ]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for k, v in value.items():
            if preserve_tool_args and k == "tool_calls" and isinstance(v, list):
                result[k] = [
                    _redact_tool_call_entry(call, preserve_example_domains=preserve_example_domains)
                    for call in v
                ]
            else:
                result[k] = redact_obj(
                    v,
                    redact_emails=redact_emails,
                    preserve_tool_args=preserve_tool_args,
                    preserve_example_domains=preserve_example_domains,
                )
        return result
    return value


def redact_conversation(
    messages: list[dict[str, Any]],
    *,
    preserve_example_domains: bool = False,
) -> list[dict[str, Any]]:
    """Redacta una lista de mensajes ChatML preservando argumentos válidos de tool_calls."""
    return redact_obj(
        messages,
        redact_emails=True,
        preserve_tool_args=True,
        preserve_example_domains=preserve_example_domains,
    )
