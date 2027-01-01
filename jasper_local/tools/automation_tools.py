"""Herramienta `gestionar_rutinas` para crear, programar, listar y ejecutar automatizaciones."""
from __future__ import annotations

import json
from typing import Any, Callable

from core.automations import BUILTIN_ROUTINE_TEMPLATES
from tools.registry import ToolContext, ToolSpec


def register_automation_tools(
    registry: Any,
    *,
    runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Registra dinámicamente `gestionar_rutinas` sin alterar las 24 herramientas canónicas."""

    def gestionar_rutinas(args: dict[str, Any], ctx: ToolContext) -> str:
        if ctx.memory is None:
            return "Memoria persistente no inicializada."

        accion = str(args.get("accion") or "listar").strip().lower()
        nombre = str(args.get("nombre") or "").strip()
        plantilla = str(args.get("plantilla") or "").strip().lower()

        if accion == "plantillas":
            templates = [
                {"id": tid, **meta}
                for tid, meta in BUILTIN_ROUTINE_TEMPLATES.items()
            ]
            return json.dumps({"total": len(templates), "plantillas": templates}, ensure_ascii=False)

        if accion == "listar":
            rutinas = ctx.memory.listar_rutinas()
            return json.dumps({"total": len(rutinas), "rutinas": rutinas}, ensure_ascii=False)

        if accion == "crear":
            tpl = BUILTIN_ROUTINE_TEMPLATES.get(plantilla) if plantilla else None
            if plantilla and tpl is None:
                valid = ", ".join(sorted(BUILTIN_ROUTINE_TEMPLATES.keys()))
                return f"Plantilla '{plantilla}' no encontrada. Disponibles: {valid}."

            final_name = nombre or (tpl["name"] if tpl else "")
            final_prompt = str(args.get("prompt") or "").strip() or (tpl["prompt"] if tpl else "")
            final_type = str(args.get("tipo_programacion") or "").strip().lower() or (
                tpl["schedule_type"] if tpl else "manual"
            )
            final_val = str(args.get("valor_programacion") or "").strip()
            if not final_val and tpl and final_type == tpl["schedule_type"]:
                final_val = tpl["schedule_value"]

            if not final_name or not final_prompt:
                return "Para crear una rutina indica 'nombre' y 'prompt', o selecciona una 'plantilla'."
            try:
                created = ctx.memory.crear_rutina(
                    name=final_name,
                    prompt=final_prompt,
                    schedule_type=final_type,
                    schedule_value=final_val,
                    enabled=True,
                )
                return json.dumps({"creada": True, "rutina": created}, ensure_ascii=False)
            except ValueError as exc:
                return json.dumps({"creada": False, "error": str(exc)}, ensure_ascii=False)

        if accion == "activar":
            if not nombre:
                return "Indica 'nombre' o id de la rutina a activar."
            updated = ctx.memory.actualizar_estado_rutina(nombre, True)
            if updated is None:
                return json.dumps({"error": f"Rutina '{nombre}' no encontrada."}, ensure_ascii=False)
            return json.dumps({"activada": True, "rutina": updated}, ensure_ascii=False)

        if accion == "pausar":
            if not nombre:
                return "Indica 'nombre' o id de la rutina a pausar."
            updated = ctx.memory.actualizar_estado_rutina(nombre, False)
            if updated is None:
                return json.dumps({"error": f"Rutina '{nombre}' no encontrada."}, ensure_ascii=False)
            return json.dumps({"pausada": True, "rutina": updated}, ensure_ascii=False)

        if accion == "eliminar":
            if not nombre:
                return "Indica 'nombre' o id de la rutina a eliminar."
            removed = ctx.memory.eliminar_rutina(nombre)
            return json.dumps({"eliminada": removed, "nombre": nombre}, ensure_ascii=False)

        if accion == "ejecutar":
            if not nombre:
                return "Indica 'nombre' o id de la rutina a ejecutar."
            routine = ctx.memory.obtener_rutina(nombre)
            if routine is None:
                return json.dumps({"error": f"Rutina '{nombre}' no encontrada."}, ensure_ascii=False)
            if runner is None:
                return json.dumps({"error": "Ejecutor de rutinas no inicializado."}, ensure_ascii=False)
            res = runner(routine)
            return json.dumps(res, ensure_ascii=False)

        return "Acción inválida. Usa: crear, listar, ejecutar, activar, pausar, eliminar o plantillas."

    registry.register(
        ToolSpec(
            name="gestionar_rutinas",
            description=(
                "Crea, lista, activa, pausa, elimina o ejecuta rutinas de automatización persistentes "
                "(manuales, cada N minutos o diarias HH:MM). Incluye plantillas listas como "
                "'briefing_diario', 'monitor_correos', 'modo_trabajo' y 'cierre_dia'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "accion": {
                        "type": "string",
                        "enum": ["crear", "listar", "ejecutar", "activar", "pausar", "eliminar", "plantillas"],
                    },
                    "nombre": {"type": "string", "description": "Nombre o ID de la rutina."},
                    "prompt": {"type": "string", "description": "Instrucción que J.A.S.P.E.R. ejecutará automáticamente."},
                    "plantilla": {
                        "type": "string",
                        "description": "Plantilla opcional: briefing_diario, monitor_correos, modo_trabajo o cierre_dia.",
                    },
                    "tipo_programacion": {
                        "type": "string",
                        "enum": ["manual", "interval_min", "daily_hhmm"],
                        "description": "Modo de disparo: manual, interval_min (cada N min) o daily_hhmm (diario HH:MM).",
                    },
                    "valor_programacion": {
                        "type": "string",
                        "description": "Minutos para interval_min (ej. '60') u hora local HH:MM para daily_hhmm (ej. '08:00').",
                    },
                },
                "required": ["accion"],
            },
            handler=gestionar_rutinas,
            risk_level="system_action",
            source="builtin_automation",
        )
    )
