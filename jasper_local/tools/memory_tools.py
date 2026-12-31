"""Herramientas de memoria semántica a largo plazo y recordatorios proactivos."""
from __future__ import annotations

import json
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

        embedding = None
        if ctx.ollama_client is not None and ctx.config is not None:
            emb_model = getattr(ctx.config, "embedding_model", "")
            if emb_model:
                embedding = ctx.ollama_client.embed(f"{categoria} {clave}: {contenido}", model=emb_model)

        fact = ctx.memory.guardar_hecho(
            content=contenido,
            category=categoria,
            key=clave,
            source="agent",
            embedding=embedding,
        )
        return json.dumps(
            {
                "guardado": True,
                "id": fact["id"],
                "category": fact["category"],
                "key": fact["key"],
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
            return json.dumps({"resultados": facts}, ensure_ascii=False)

        q_emb = None
        if ctx.ollama_client is not None and ctx.config is not None:
            emb_model = getattr(ctx.config, "embedding_model", "")
            if emb_model:
                q_emb = ctx.ollama_client.embed(consulta, model=emb_model)

        facts = ctx.memory.buscar_hechos(consulta, query_embedding=q_emb, limite=limite)
        return json.dumps({"consulta": consulta, "resultados": facts}, ensure_ascii=False)

    def gestionar_recordatorio(args: dict[str, Any], ctx: ToolContext) -> str:
        if ctx.memory is None:
            return "Memoria persistente no inicializada."
        accion = str(args.get("accion") or "listar").lower().strip()
        if accion == "crear":
            titulo = str(args.get("titulo") or "").strip()
            fecha_iso = str(args.get("fecha_iso") or "").strip()
            detalles = str(args.get("detalles") or "").strip()
            if not titulo or not fecha_iso:
                return "Para crear un recordatorio indica 'titulo' y 'fecha_iso' (ej. 2026-12-31T18:00:00+00:00)."
            item = ctx.memory.crear_recordatorio(titulo, fecha_iso, detalles)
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
                    "categoria": {"type": "string", "description": "Ej: preferencia, proyecto, hardware, entorno."},
                    "clave": {"type": "string", "description": "Clave corta opcional para actualizar el hecho si ya existe."},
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
            description="Busca hechos, preferencias o contexto previo en la memoria a largo plazo (búsqueda híbrida FTS5 + embeddings).",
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
            description="Crea, lista, completa o elimina recordatorios persistentes monitoreados por el daemon proactivo.",
            parameters={
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["crear", "listar", "completar", "eliminar"]},
                    "titulo": {"type": "string", "description": "Título del recordatorio."},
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
