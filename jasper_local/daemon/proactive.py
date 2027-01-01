"""Daemon proactivo estilo J.A.R.V.I.S.: telemetría con histéresis, recordatorios y watcher de logs."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

from config import JasperConfig
from core.events import AgentEvent, EventBus
from core.logging_utils import get_logger
from core.memory import JasperMemory
from tools.system_tools import collect_telemetry_snapshot

logger = get_logger("proactive")

LOG_ERROR_MARKERS = ("error:", "traceback", "exit code: 1", "critical", "fatal")


class ProactiveDaemon:
    """
    Ejecuta comprobaciones periódicas en segundo plano:
      - Umbrales de CPU/RAM/Disco (requiere 2 lecturas consecutivas + cooldown).
      - Recordatorios vencidos almacenados en SQLite.
      - Cambios en workspace/logs/*.log con errores de compilación o runtime.
    """

    def __init__(
        self,
        config: JasperConfig,
        memory: JasperMemory,
        event_bus: EventBus,
        telemetry_fn: Callable[[], dict[str, Any]] = collect_telemetry_snapshot,
        automation_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self.memory = memory
        self.event_bus = event_bus
        self._telemetry_fn = telemetry_fn
        self._automation_runner = automation_runner
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._consecutive_hits: dict[str, int] = {}
        self._last_alert_at: dict[str, float] = {}
        self._log_offsets: dict[str, int] = {}

    def start(self) -> None:
        if not self.config.proactive_enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="jasper-proactive"
        )
        self._thread.start()
        logger.info("Daemon proactivo iniciado (intervalo=%ss).", self.config.proactive_interval_sec)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    def _can_emit(self, key: str, now_mono: float) -> bool:
        last = self._last_alert_at.get(key)
        if last is None:
            return True
        return (now_mono - last) >= self.config.alert_cooldown_sec

    def _emit_alert(
        self,
        *,
        source: str,
        severity: str,
        message: str,
        metric_key: str,
        payload: dict[str, Any] | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        ts = now_mono if now_mono is not None else time.monotonic()
        self._last_alert_at[metric_key] = ts
        alert = self.memory.registrar_alerta(
            source=source,
            severity=severity,
            message=message,
            metric_key=metric_key,
            payload=payload,
        )
        self.event_bus.publish(
            AgentEvent(type="proactive_alert", session_id="global", payload=alert)
        )
        return alert

    def run_once(self, now_mono: float | None = None) -> list[dict[str, Any]]:
        """Ejecuta un ciclo de inspección completo (también invocable desde tests)."""
        ts = now_mono if now_mono is not None else time.monotonic()
        emitted: list[dict[str, Any]] = []

        # 1) Recursos del sistema con histéresis de 2 muestras consecutivas
        try:
            snap = self._telemetry_fn()
            checks = [
                ("cpu", float(snap["cpu"]["usagePercent"]), self.config.cpu_warn_pct, "CPU"),
                ("ram", float(snap["memory"]["usagePercent"]), self.config.ram_warn_pct, "RAM"),
                ("disk", float(snap["disk"]["usagePercent"]), self.config.disk_warn_pct, "Disco"),
            ]
            for key, value, threshold, label in checks:
                if value >= threshold:
                    hits = self._consecutive_hits.get(key, 0) + 1
                    self._consecutive_hits[key] = hits
                    if hits >= 2 and self._can_emit(key, ts):
                        sev = "critical" if value >= min(98.0, threshold + 7.0) else "warning"
                        msg = (
                            f"{label} sostenida en {value:.1f}% (umbral {threshold:.0f}%). "
                            "Recomiendo inspeccionar procesos activos."
                        )
                        emitted.append(
                            self._emit_alert(
                                source="telemetry",
                                severity=sev,
                                message=msg,
                                metric_key=key,
                                payload={"value": value, "threshold": threshold},
                                now_mono=ts,
                            )
                        )
                else:
                    self._consecutive_hits[key] = 0
        except Exception as exc:
            logger.debug("Error en comprobación de telemetría proactiva: %s", exc)

        # 2) Recordatorios vencidos
        try:
            due_items = self.memory.obtener_recordatorios_vencidos()
            for item in due_items:
                msg = f"Recordatorio vencido: {item['title']}"
                if item.get("details"):
                    msg += f" — {item['details']}"
                alert = self._emit_alert(
                    source="reminder",
                    severity="info",
                    message=msg,
                    metric_key=f"reminder:{item['id']}",
                    payload={"reminder_id": item["id"], "due_at": item["due_at"]},
                    now_mono=ts,
                )
                self.event_bus.publish(
                    AgentEvent(type="reminder_due", session_id="global", payload=item)
                )
                emitted.append(alert)
        except Exception as exc:
            logger.debug("Error comprobando recordatorios: %s", exc)

        # 3) Watcher ligero de workspace/logs/*.log
        logs_dir: Path = self.config.workspace_dir / "logs"
        if logs_dir.is_dir():
            for log_file in logs_dir.glob("*.log"):
                try:
                    key = str(log_file.resolve())
                    size = log_file.stat().st_size
                    prev_offset = self._log_offsets.get(key)
                    if prev_offset is None:
                        # Inicializar puntero para no disparar alertas viejas al arrancar
                        self._log_offsets[key] = size
                        continue
                    if size <= prev_offset:
                        self._log_offsets[key] = size
                        continue
                    with log_file.open("r", encoding="utf-8", errors="ignore") as fh:
                        fh.seek(prev_offset)
                        new_text = fh.read(16384)
                    self._log_offsets[key] = size
                    low = new_text.lower()
                    if any(marker in low for marker in LOG_ERROR_MARKERS):
                        metric_key = f"log:{log_file.name}"
                        if self._can_emit(metric_key, ts):
                            first_line = next(
                                (
                                    ln.strip()[:140]
                                    for ln in new_text.splitlines()
                                    if any(m in ln.lower() for m in LOG_ERROR_MARKERS)
                                ),
                                "Error detectado en log.",
                            )
                            emitted.append(
                                self._emit_alert(
                                    source="log_watcher",
                                    severity="warning",
                                    message=f"Anomalía detectada en logs/{log_file.name}: {first_line}",
                                    metric_key=metric_key,
                                    payload={"file": f"logs/{log_file.name}"},
                                    now_mono=ts,
                                )
                            )
                except OSError:
                    continue

        # 4) Rutinas de automatización programadas vencidas
        if self._automation_runner is not None and hasattr(self.memory, "obtener_rutinas_pendientes"):
            try:
                for routine in self.memory.obtener_rutinas_pendientes():
                    result = self._automation_runner(routine) or {}
                    summary = str(result.get("summary") or "").strip()
                    r_name = str(routine.get("name") or routine.get("id") or "rutina")
                    status = str(result.get("status") or ("ok" if result.get("ok") else "error"))
                    self.event_bus.publish(
                        AgentEvent(
                            type="automation_executed",
                            session_id="global",
                            payload={
                                "id": routine.get("id"),
                                "name": r_name,
                                "status": status,
                                "summary": summary,
                            },
                        )
                    )
                    sev = "warning" if status == "error" else "info"
                    emitted.append(
                        self._emit_alert(
                            source="automation",
                            severity=sev,
                            message=f"[Rutina · {r_name}] {summary[:280]}",
                            metric_key=f"automation:{routine.get('id')}",
                            payload={"routine_id": routine.get("id"), "status": status},
                            now_mono=ts,
                        )
                    )
            except Exception as exc:
                logger.warning("Error comprobando rutinas programadas: %s", exc)

        return emitted

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.run_once()
            self._stop_event.wait(self.config.proactive_interval_sec)
