"""Herramientas de memoria semántica a largo plazo y recordatorios proactivos."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from core.policy import RiskLevel
from tools.registry import ToolContext, ToolSpec


def register_memory_tools(registry: Any) -> None:
    def guardar_memoria(args: dict[str, Any], ctx: ToolContext) -> str:
        if ctx.memory is None:
            return "Memoria persistente no inicializada."
        contenido = str(args.get("contenido") or "").strip()
        if not contenido:
            return "El contenido a recordar no puede estar vacío."
        categoria = str(args.get("categoria") or "general").strip()
        clave = str(args.get("clave") or "").strip()
        fijar = bool(args.get("fijar", False))
        expires_at: str | None = None
        raw_exp = args.get("expira_en_dias")
        if raw_exp is not None and str(raw_exp).strip() != "":
            try:
                dias = float(raw_exp)
                if 0 < dias <= 3650:
                    expires_at = (
                        datetime.now(timezone.utc) + timedelta(days=dias)
                    ).replace(microsecond=0).isoformat()
            except (TypeError, ValueError):
                return "El parámetro 'expira_en_dias' debe ser numérico positivo."

        embedding = None
        if ctx.llm_client is not None and ctx.config is not None:
            emb_model = getattr(ctx.config, "embedding_model", "")
            if emb_model:
                embedding = ctx.llm_client.embed(f"{categoria} {clave}: {contenido}", model=emb_model)

        fact = ctx.memory.guardar_hecho(
            content=contenido,
            category=categoria,
            key=clave,
            source="agent",
            embedding=embedding,
            pinned=fijar,
            expires_at=expires_at,
        )
        return json.dumps(
            {
                "guardado": True,
                "id": fact["id"],
                "category": fact["category"],
                "key": fact["key"],
                "pinned": bool(fact.get("pinned", False)),
                "expires_at": fact.get("expires_at"),
                "con_embedding": embedding is not None,
            },
            ensure_ascii=False,
        )

    def buscar_memoria(args: dict[str, Any], ctx: ToolContext) -> str:
        if ctx.memory is None:
            return "Memoria persistente no inicializada."
        consulta = str(args.get("consulta") or "").strip()
        limite = max(1, min(15, int(args.get("limite") or 6)))
        if not consulta:
            facts = ctx.memory.listar_hechos(limite=limite)
            return json.dumps({"resultados": facts, "episodios": []}, ensure_ascii=False)

        q_emb = None
        if ctx.llm_client is not None and ctx.config is not None:
            emb_model = getattr(ctx.config, "embedding_model", "")
            if emb_model:
                q_emb = ctx.llm_client.embed(consulta, model=emb_model)

        facts = ctx.memory.buscar_hechos(consulta, query_embedding=q_emb, limite=limite)
        episodes = (
            ctx.memory.buscar_episodios(consulta, limite=2)
            if hasattr(ctx.memory, "buscar_episodios")
            else []
        )
        return json.dumps(
            {"consulta": consulta, "resultados": facts, "episodios": episodes},
            ensure_ascii=False,
        )

    def gestionar_recordatorio(args: dict[str, Any], ctx: ToolContext) -> str:
        if ctx.memory is None:
            return "Memoria persistente no inicializada."
        accion = str(args.get("accion") or "listar").lower().strip()
        if accion == "crear":
            titulo = str(args.get("titulo") or "").strip()
            raw_minutos = args.get("en_minutos")
            fecha_iso = str(args.get("fecha_iso") or "").strip()
            detalles = str(args.get("detalles") or "").strip()
            if not titulo:
                return "Para crear un recordatorio indica 'titulo' y 'en_minutos' o 'fecha_iso'."

            due_iso = ""
            if raw_minutos is not None and str(raw_minutos).strip() != "":
                try:
                    minutos = float(raw_minutos)
                except (TypeError, ValueError):
                    return "El parámetro 'en_minutos' debe ser numérico (ej. 30 o 60)."
                if not (0 < minutos <= 525600):
                    return "El parámetro 'en_minutos' debe estar entre >0 y 525600 (1 año)."
                due_iso = (
                    datetime.now(timezone.utc) + timedelta(minutes=minutos)
                ).replace(microsecond=0).isoformat()
            elif fecha_iso:
                try:
                    parsed_dt = datetime.fromisoformat(fecha_iso.replace("Z", "+00:00"))
                except ValueError:
                    return (
                        f"Formato inválido para 'fecha_iso': '{fecha_iso}'. "
                        "Usa ISO-8601 (ej. 2026-12-31T18:00:00+00:00) o 'en_minutos'."
                    )
                if parsed_dt.tzinfo is None:
                    parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                due_iso = parsed_dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()
            else:
                return (
                    "Para crear un recordatorio indica 'en_minutos' (preferible para tiempos relativos) "
                    "o 'fecha_iso' (ej. 2026-12-31T18:00:00+00:00)."
                )

            item = ctx.memory.crear_recordatorio(titulo, due_iso, detalles)
            return json.dumps({"creado": True, "recordatorio": item}, ensure_ascii=False)
        if accion == "listar":
            return json.dumps({"recordatorios": ctx.memory.listar_recordatorios()}, ensure_ascii=False)
        if accion == "completar":
            rid = str(args.get("id") or "").strip()
            ok = ctx.memory.completar_recordatorio(rid)
            return json.dumps({"completado": ok, "id": rid}, ensure_ascii=False)
        if accion == "eliminar":
            rid = str(args.get("id") or "").strip()
            ok = ctx.memory.eliminar_recordatorio(rid)
            return json.dumps({"eliminado": ok, "id": rid}, ensure_ascii=False)
        return "Acción inválida. Usa: crear, listar, completar o eliminar."

    registry.register(
        ToolSpec(
            name="guardar_memoria",
            description="Guarda un hecho, preferencia o contexto de proyecto en la memoria persistente a largo plazo (SQLite + FTS5 + embeddings).",
            parameters={
                "type": "object",
                "properties": {
                    "contenido": {"type": "string", "description": "Información concisa y factual a recordar."},
                    "categoria": {"type": "string", "description": "Ej: preferencia, proyecto, hardware, entorno, perfil."},
                    "clave": {"type": "string", "description": "Clave corta opcional para actualizar el hecho si ya existe."},
                    "fijar": {"type": "boolean", "description": "Si es true, fija este hecho en el perfil núcleo permanente."},
                    "expira_en_dias": {"type": "number", "description": "Días hasta expirar (opcional para datos temporales)."},
                },
                "required": ["contenido"],
            },
            handler=guardar_memoria,
            risk_level=RiskLevel.READ_ONLY,
            required=["contenido"],
        )
    )

    registry.register(
        ToolSpec(
            name="buscar_memoria",
            description="Busca hechos, preferencias y episodios previos en la memoria a largo plazo (FTS5 + embeddings + recencia).",
            parameters={
                "type": "object",
                "properties": {
                    "consulta": {"type": "string", "description": "Términos o pregunta a buscar."},
                    "limite": {"type": "integer", "description": "Máximo de resultados (defecto 6)."},
                },
                "required": [],
            },
            handler=buscar_memoria,
            risk_level=RiskLevel.READ_ONLY,
        )
    )

    registry.register(
        ToolSpec(
            name="gestionar_recordatorio",
            description="Crea, lista, completa o elimina recordatorios persistentes monitoreados por el daemon proactivo. Soporta en_minutos (relativo) o fecha_iso (UTC).",
            parameters={
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["crear", "listar", "completar", "eliminar"]},
                    "titulo": {"type": "string", "description": "Título del recordatorio."},
                    "en_minutos": {"type": "number", "description": "Minutos desde ahora para programar el recordatorio (preferible a calcular fecha_iso manualmente)."},
                    "fecha_iso": {"type": "string", "description": "Fecha/hora ISO-8601 UTC."},
                    "detalles": {"type": "string", "description": "Detalles adicionales."},
                    "id": {"type": "string", "description": "ID del recordatorio para completar/eliminar."},
                },
                "required": ["accion"],
            },
            handler=gestionar_recordatorio,
            risk_level=RiskLevel.READ_ONLY,
            required=["accion"],
        )
    )
