"""PolicyEngine y ConfirmationGate desacoplados para control de seguridad operativa."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable


class RiskLevel(str, Enum):
    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
    SYSTEM_ACTION = "system_action"
    DESTRUCTIVE = "destructive"


@dataclass
class AffectedFileDetail:
    path: str
    extension: str
    sizeBytes: int
    modifiedToday: bool
    modifiedAt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConfirmationRequest:
    token: str
    session_id: str
    toolName: str
    actionLabel: str
    targetPath: str
    riskLevel: str  # "medio" | "alto" para compatibilidad directa con la UI
    riskSummary: str
    affectedFiles: list[dict[str, Any]] = field(default_factory=list)
    status: str = "pending"
    createdAt: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "toolName": self.toolName,
            "actionLabel": self.actionLabel,
            "targetPath": self.targetPath,
            "riskLevel": self.riskLevel,
            "riskSummary": self.riskSummary,
            "affectedFiles": self.affectedFiles,
            "status": self.status,
            "createdAt": self.createdAt,
        }


@dataclass
class _StoredConfirmation:
    request: ConfirmationRequest
    args: dict[str, Any]
    execute_fn: Callable[[], str]
    expires_at: float
    risk_enum: RiskLevel


def summarize_args(args: dict[str, Any]) -> str:
    if not args:
        return "Sin parámetros"
    parts = []
    for k, val in args.items():
        if isinstance(val, str):
            shown = f"{val[:48]}…" if len(val) > 48 else val
            parts.append(f'{k}: "{shown}"')
        else:
            parts.append(f"{k}: {val!r}")
    return ", ".join(parts)


class PolicyEngine:
    """
    Centraliza evaluación de riesgos, confirmaciones explícitas (con TTL y validación
    de sesión) y auditoría persistente, sin acoplarse a `input()` de consola.
    """

    DEFAULT_TTL_SEC = 300.0

    def __init__(
        self,
        audit_callback: Callable[..., Any] | None = None,
        interactive_confirmer: Callable[[ConfirmationRequest], bool] | None = None,
        ttl_sec: float = DEFAULT_TTL_SEC,
    ) -> None:
        self._lock = threading.RLock()
        self._pending: dict[str, _StoredConfirmation] = {}
        self._audit_callback = audit_callback
        self._interactive_confirmer = interactive_confirmer
        self._ttl_sec = ttl_sec

    def set_interactive_confirmer(
        self, confirmer: Callable[[ConfirmationRequest], bool] | None
    ) -> None:
        """Permite activar confirmación en línea para CLI/Voz o desactivarla para Web API."""
        with self._lock:
            self._interactive_confirmer = confirmer

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [tok for tok, item in self._pending.items() if now > item.expires_at]
        for tok in expired:
            self._pending.pop(tok, None)

    def _audit(
        self,
        session_id: str,
        tool_name: str,
        status: str,
        args: dict[str, Any],
        result_summary: str,
        duration_ms: int,
        risk_level: RiskLevel,
    ) -> None:
        if self._audit_callback is None:
            return
        try:
            self._audit_callback(
                session_id=session_id,
                tool_name=tool_name,
                status=status,
                args_summary=summarize_args(args),
                result_summary=result_summary,
                duration_ms=duration_ms,
                risk_level=risk_level.value,
            )
        except Exception:
            pass

    def require_confirmation(
        self,
        *,
        session_id: str,
        tool_name: str,
        action_label: str,
        target_path: str,
        risk_summary: str,
        risk_enum: RiskLevel,
        args: dict[str, Any],
        execute_fn: Callable[[], str],
        affected_files: list[AffectedFileDetail] | None = None,
    ) -> tuple[bool, str, ConfirmationRequest | None]:
        """
        Evalúa una acción sensible.
        Si hay un `interactive_confirmer` (modo CLI/Voz), pregunta al instante.
        En caso contrario (modo Web/Daemon), almacena un token temporal y devuelve
        `(False, mensaje_bloqueado, ConfirmationRequest)`.
        """
        files_payload = [f.to_dict() for f in (affected_files or [])]
        ui_level = "alto" if risk_enum == RiskLevel.DESTRUCTIVE else "medio"
        token = str(uuid.uuid4())
        request = ConfirmationRequest(
            token=token,
            session_id=session_id,
            toolName=tool_name,
            actionLabel=action_label,
            targetPath=target_path,
            riskLevel=ui_level,
            riskSummary=risk_summary,
            affectedFiles=files_payload,
        )

        with self._lock:
            self._purge_expired()
            confirmer = self._interactive_confirmer

        if confirmer is not None:
            approved = False
            try:
                approved = bool(confirmer(request))
            except Exception:
                approved = False
            started = time.monotonic()
            if approved:
                result = execute_fn()
                elapsed = max(1, int((time.monotonic() - started) * 1000))
                request.status = "confirmed"
                self._audit(session_id, tool_name, "confirmed", args, result, elapsed, risk_enum)
                return True, result, request
            elapsed = max(1, int((time.monotonic() - started) * 1000))
            request.status = "cancelled"
            msg = f"Acción cancelada por protocolo: {action_label}. No se realizaron cambios."
            self._audit(session_id, tool_name, "cancelled", args, msg, elapsed, risk_enum)
            return False, msg, request

        with self._lock:
            self._pending[token] = _StoredConfirmation(
                request=request,
                args=dict(args),
                execute_fn=execute_fn,
                expires_at=time.monotonic() + self._ttl_sec,
                risk_enum=risk_enum,
            )

        self._audit(
            session_id,
            tool_name,
            "blocked",
            args,
            f"Bloqueado por protocolo de seguridad: {action_label}",
            1,
            risk_enum,
        )
        blocked_msg = (
            "estado=bloqueado_por_protocolo_de_seguridad | "
            f"requiere_confirmacion_explicita=true | token={token} | "
            f"accion={action_label} | riesgo={risk_summary} | "
            "No afirmes haber ejecutado la acción. Informa a Arturo del riesgo exacto y exige confirmación."
        )
        return False, blocked_msg, request

    def resolve_confirmation(
        self, token: str, session_id: str, approved: bool
    ) -> dict[str, Any]:
        """Resuelve una confirmación pendiente emitida previamente."""
        with self._lock:
            self._purge_expired()
            stored = self._pending.get(token)
            if stored is None:
                raise ValueError("Token de confirmación inválido, ya procesado o expirado.")
            if stored.request.session_id != session_id:
                raise ValueError("El token de confirmación no corresponde a la sesión activa.")
            self._pending.pop(token, None)

        started = time.monotonic()
        if not approved:
            duration_ms = max(1, int((time.monotonic() - started) * 1000))
            summary = f"Acción cancelada por Arturo: {stored.request.actionLabel}"
            stored.request.status = "cancelled"
            self._audit(
                session_id,
                stored.request.toolName,
                "cancelled",
                stored.args,
                summary,
                duration_ms,
                stored.risk_enum,
            )
            return {
                "status": "cancelled",
                "reply": f"Acción cancelada: {stored.request.actionLabel}. Archivos preservados intactos.",
                "toolTrace": {
                    "id": str(uuid.uuid4()),
                    "name": stored.request.toolName,
                    "args": stored.args,
                    "status": "cancelled",
                    "durationMs": duration_ms,
                    "summary": summary,
                    "output": {"cancelado": True, "ruta": stored.request.targetPath},
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            }

        try:
            result = stored.execute_fn()
            status = "confirmed"
            reply = f"Confirmación registrada y ejecutada. {result}"
            output: Any = {"resultado": result}
        except Exception as exc:
            result = f"Error ejecutando acción confirmada: {exc}"
            status = "error"
            reply = result
            output = {"error": str(exc)}

        duration_ms = max(1, int((time.monotonic() - started) * 1000))
        stored.request.status = status
        self._audit(
            session_id,
            stored.request.toolName,
            status,
            stored.args,
            result,
            duration_ms,
            stored.risk_enum,
        )
        return {
            "status": status,
            "reply": reply,
            "toolTrace": {
                "id": str(uuid.uuid4()),
                "name": stored.request.toolName,
                "args": stored.args,
                "status": status,
                "durationMs": duration_ms,
                "summary": result[:240],
                "output": output,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        }

    def list_pending(self, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self._purge_expired()
            items = list(self._pending.values())
        if session_id:
            items = [i for i in items if i.request.session_id == session_id]
        return [i.request.to_dict() for i in items]
