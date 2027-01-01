"""Motor de automatización de rutinas programables y bajo demanda para J.A.S.P.E.R."""
from __future__ import annotations

from typing import Any

from config import JasperConfig
from core.events import EventBus
from core.logging_utils import get_logger
from core.memory import JasperMemory
from core.policy import PolicyEngine
from tools.registry import ToolRegistry

logger = get_logger("automations")

BUILTIN_ROUTINE_TEMPLATES: dict[str, dict[str, str]] = {
    "briefing_diario": {
        "name": "Briefing diario",
        "description": "Resume agenda de hoy, tareas pendientes prioritarias y correos recientes.",
        "schedule_type": "daily_hhmm",
        "schedule_value": "08:00",
        "prompt": (
            "Ejecuta un briefing matutino conciso: revisa mi agenda de hoy con gestionar_agenda, "
            "lista tareas pendientes de prioridad alta con gestionar_tareas y resume los correos "
            "no leídos más importantes con gestionar_correo (accion='resumen_pendientes')."
        ),
    },
    "monitor_correos": {
        "name": "Monitor de correos",
        "description": "Revisa periódicamente correos no leídos buscando facturas, fechas límite o pendientes.",
        "schedule_type": "interval_min",
        "schedule_value": "60",
        "prompt": (
            "Revisa mis correos no leídos con gestionar_correo (accion='resumen_pendientes', limite=10). "
            "Solo destaca los correos que tengan señales de acción (facturas, vencimientos, reuniones o respuestas urgentes)."
        ),
    },
    "modo_trabajo": {
        "name": "Modo trabajo",
        "description": "Prepara diagnóstico del sistema y muestra pendientes prioritarios del día.",
        "schedule_type": "manual",
        "schedule_value": "",
        "prompt": (
            "Prepara mi entorno de trabajo: ejecuta estado_sistema para confirmar que el equipo está nominal, "
            "lista mis tareas pendientes con gestionar_tareas y revisa eventos de hoy con gestionar_agenda."
        ),
    },
    "cierre_dia": {
        "name": "Cierre del día",
        "description": "Revisa tareas restantes, agenda de mañana y guarda un breve resumen operativo.",
        "schedule_type": "daily_hhmm",
        "schedule_value": "20:00",
        "prompt": (
            "Haz el cierre operativo del día: revisa tareas pendientes con gestionar_tareas, "
            "revisa eventos de mañana o próximos con gestionar_agenda y resume en 4 viñetas qué queda pendiente."
        ),
    },
}


def run_automation_routine(
    routine: dict[str, Any],
    *,
    config: JasperConfig,
    memory: JasperMemory,
    registry: ToolRegistry,
    event_bus: EventBus,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """
    Ejecuta una rutina usando un JasperBrain aislado en sesión `auto-<id>`.
    No adjunta `interactive_confirmer`: cualquier acción riesgosa queda bloqueada
    de forma segura y reportada en el resumen sin colgar el daemon en `input()`.
    """
    from core.brain import JasperBrain

    routine_id = str(routine.get("id") or "")
    routine_name = str(routine.get("name") or routine_id[:8] or "rutina")
    prompt = str(routine.get("prompt") or "").strip()
    if not prompt:
        summary = "Rutina sin prompt configurado."
        if routine_id:
            memory.registrar_ejecucion_rutina(routine_id, "error", summary)
        return {"ok": False, "status": "error", "routine": routine_name, "summary": summary, "pending_confirmation": None}

    policy = PolicyEngine(audit_callback=memory.registrar_auditoria)
    session_id = f"auto-{routine_id[:8] or 'run'}"
    brain = JasperBrain(
        memory=memory,
        config=config,
        llm_client=llm_client,
        policy=policy,
        registry=registry,
        event_bus=event_bus,
        model=config.model,
        session_id=session_id,
    )

    try:
        res = brain.procesar_turno(prompt, modo_voz=False, think=False)
        if res.pending_confirmation is not None:
            status = "confirmation_required"
        elif res.error:
            status = "error"
        else:
            status = "ok"
        summary = (res.reply or "").strip() or "Rutina ejecutada sin salida adicional."
        if routine_id:
            memory.registrar_ejecucion_rutina(routine_id, status, summary)
        return {
            "ok": not res.error,
            "status": status,
            "routine": routine_name,
            "summary": summary,
            "pending_confirmation": res.pending_confirmation,
        }
    except Exception as exc:
        logger.warning("Error ejecutando rutina '%s': %s", routine_name, exc)
        summary = f"Error ejecutando rutina '{routine_name}': {exc}"
        if routine_id:
            memory.registrar_ejecucion_rutina(routine_id, "error", summary)
        return {
            "ok": False,
            "status": "error",
            "routine": routine_name,
            "summary": summary,
            "pending_confirmation": None,
        }
