"""Núcleo cognitivo J.A.S.P.E.R. v2: streaming, memoria 3 niveles, PolicyEngine, detección de bucles y logs PII-safe."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from config import (
    CONFIG,
    JasperConfig,
    SYSTEM_PROMPT,
    build_system_prompt,
    build_turn_context_block,
    format_daily_runtime_context,
)
from core.events import AgentEvent, EventBus
from core.logging_utils import TurnMetrics, get_logger
from core.memory import JasperMemory
from core.llm_client import LLMClient
from core.policy import ConfirmationRequest, PolicyEngine, summarize_args
from modules.vision import cleanup_temp_captures
from tools import ToolContext, ToolRegistry, build_default_registry
from training.pii_redactor import redact_obj, redact_text

logger = get_logger("brain")


@dataclass
class TurnResult:
    """Resultado estructurado de un turno completo."""

    reply: str
    thinking: str = ""
    tool_traces: list[dict[str, Any]] = field(default_factory=list)
    pending_confirmation: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    model_used: str = ""
    error: bool = False


def prune_history_tool_safe(
    messages: list[dict[str, Any]],
    max_messages: int,
    max_images: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    Poda el historial sin dejar mensajes `role='tool'` huérfanos sin su
    `assistant(tool_calls)` previo, y elimina imágenes excedentes devolviendo
    las rutas purgadas para limpiar archivos temporales.
    """
    if not messages:
        return [], [], []

    pruned_messages: list[dict[str, Any]] = []
    system_msg = messages[0] if messages[0].get("role") == "system" else None
    rest = messages[1:] if system_msg else list(messages)

    if len(rest) > max_messages:
        cut_idx = len(rest) - max_messages
        # Retroceder o avanzar para no cortar un bloque assistant(tool_calls) -> tool
        while cut_idx < len(rest) and rest[cut_idx].get("role") == "tool":
            cut_idx += 1
        pruned_messages = rest[:cut_idx]
        rest = rest[cut_idx:]

    # Garantizar invariante: nunca iniciar `rest` con `role == 'tool'`
    while rest and rest[0].get("role") == "tool":
        pruned_messages.append(rest.pop(0))

    removed_images: list[str] = []
    # Imágenes en mensajes podados
    for msg in pruned_messages:
        for p in msg.get("images") or []:
            if isinstance(p, str) and p:
                removed_images.append(p)

    # Limitar imágenes restantes a `max_images`
    img_indices = [
        idx for idx, msg in enumerate(rest)
        if isinstance(msg.get("images"), list) and len(msg["images"]) > 0
    ]
    excess = len(img_indices) - max_images
    if excess > 0:
        for idx in img_indices[:excess]:
            old_paths = rest[idx].pop("images", [])
            for p in old_paths:
                if isinstance(p, str) and p:
                    removed_images.append(p)

    result = ([system_msg] if system_msg else []) + rest
    return result, pruned_messages, removed_images


def _build_compact_summary(previous_summary: str, dropped_messages: list[dict[str, Any]]) -> str:
    """Compacta mensajes antiguos en bloques estructurados sin costo extra de inferencia."""
    temas: list[str] = []
    herramientas: list[str] = []
    conclusiones: list[str] = []

    for msg in dropped_messages:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip().replace("\n", " ")
        if role == "user" and content:
            temas.append(content[:90])
        elif role == "assistant":
            for tc in msg.get("tool_calls") or []:
                name = str(((tc or {}).get("function") or {}).get("name") or "").strip()
                if name and name not in herramientas:
                    herramientas.append(name)
            if content:
                conclusiones.append(content[:100])
        elif role == "tool" and msg.get("tool_name"):
            tname = str(msg["tool_name"]).strip()
            if tname and tname not in herramientas:
                herramientas.append(tname)

    if not (temas or herramientas or conclusiones):
        return previous_summary

    blocks: list[str] = []
    if temas:
        blocks.append(f"Temas: {'; '.join(temas[-4:])}")
    if herramientas:
        blocks.append(f"Herramientas: {', '.join(herramientas[-8:])}")
    if conclusiones:
        blocks.append(f"Conclusiones: {'; '.join(conclusiones[-4:])}")

    merged = " | ".join(blocks)
    combined = f"{previous_summary} || {merged}".strip(" |") if previous_summary else merged
    return combined[-950:]


def _build_recovery_hint(
    tool_name: str,
    result: str,
    trace_status: str,
    available_tools: list[str],
) -> str:
    """Genera una sugerencia interna breve ante errores recuperables (nunca ante bloqueos de seguridad)."""
    if trace_status == "blocked" or "bloqueado_por_protocolo_de_seguridad" in (result or ""):
        return ""
    low = (result or "").lower()
    hint = ""
    if "herramienta no registrada" in low:
        names = ", ".join(available_tools)
        hint = f"La herramienta '{tool_name}' no existe. Usa únicamente herramientas disponibles: {names}."
    elif (
        "faltan parámetros requeridos" in low
        or "acción inválida" in low
        or "no reconocida" in low
    ):
        hint = f"Corrige los argumentos requeridos para '{tool_name}' y reintenta una sola vez."
    elif "archivo no encontrado" in low or "ruta no encontrada" in low:
        hint = "Usa gestionar_archivo(accion='listar', ruta='') o consultar_proyecto para ubicar la ruta real antes de reintentar."
    elif "no se encontró el fragmento exacto" in low or ("aparece " in low and " veces en " in low):
        hint = "Lee el archivo con gestionar_archivo(accion='leer', ruta=...) y reintenta parchear_archivo con un bloque exacto y único."
    elif "exit code:" in low and "exit code: 0" not in low:
        hint = "Diagnostica la causa raíz en STDERR, corrige el archivo o comando si procede y verifica nuevamente."

    if not hint:
        return ""
    return f"\n[Sugerencia interna de recuperación]: {hint}"


class JasperBrain:
    """Orquesta razonamiento multimodal, streaming, herramientas, memoria y seguridad."""

    def __init__(
        self,
        memory: JasperMemory,
        config: JasperConfig | None = None,
        llm_client: Any | None = None,
        policy: PolicyEngine | None = None,
        registry: ToolRegistry | None = None,
        event_bus: EventBus | None = None,
        model: str | None = None,
        session_id: str = "default",
    ) -> None:
        self.config = config or CONFIG
        self.memory = memory
        self.model = model or self.config.model
        self.session_id = session_id
        if llm_client is not None:
            self.client = llm_client
        elif getattr(self.config, "llm_provider", "llamacpp") == "gemini":
            from core.gemini_client import GeminiClient

            self.client = GeminiClient(
                api_key=self.config.gemini_api_key,
                base_url=self.config.gemini_base_url,
                timeout_sec=self.config.llm_timeout_sec,
            )
        else:
            self.client = LLMClient(
                base_url=self.config.llm_url,
                timeout_sec=self.config.llm_timeout_sec,
                allow_remote=self.config.allow_remote_llm,
                api_key=self.config.llm_api_key,
            )
        self.event_bus = event_bus or EventBus()
        self.policy = policy or PolicyEngine(audit_callback=self.memory.registrar_auditoria)
        self.registry = registry or build_default_registry(self.config.workspace_dir)

        self.memory.crear_sesion(self.session_id)
        self.historial: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self.historial.extend(
            self.memory.cargar_historial(self.session_id, limite=self.config.max_history_messages)
        )

    def switch_session(self, session_id: str) -> None:
        """Cambia la sesión activa cargando su historial persistido."""
        self.session_id = session_id
        self.memory.crear_sesion(session_id)
        self.historial = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.historial.extend(
            self.memory.cargar_historial(session_id, limite=self.config.max_history_messages)
        )

    def verificar_llm(self) -> bool:
        """Verifica conexión con el proveedor LLM activo (llama.cpp o Gemini API)."""
        if getattr(self.config, "llm_provider", "llamacpp") == "gemini":
            try:
                if hasattr(self.client, "is_healthy") and self.client.is_healthy(timeout=8.0):
                    return True
                print(
                    f"J.A.S.P.E.R.: No se pudo validar Gemini API para el modelo '{self.model}'. "
                    "Verifica GEMINI_API_KEY en jasper_local/.env (https://aistudio.google.com/apikey)."
                )
                return False
            except Exception as exc:
                print(f"J.A.S.P.E.R.: Error conectando con Gemini API ({exc}).")
                return False
        try:
            if hasattr(self.client, "is_healthy") and self.client.is_healthy(timeout=2.0):
                if self.client.has_model(self.model):
                    return True
            print(f"J.A.S.P.E.R.: Modelo '{self.model}' no está disponible en {self.config.llm_url}.")
            print("Coloca tu archivo .gguf (y mmproj-*.gguf) en jasper_local/models/ y ejecuta python setup_runtime.py.")
            return False
        except Exception as exc:
            print(
                f"J.A.S.P.E.R.: Servidor LLM local no responde en {self.config.llm_url} ({exc}). "
                "Verifica `python setup_runtime.py --check`."
            )
            return False

    def reiniciar_sesion(self) -> None:
        """Limpia el historial en RAM y SQLite para la sesión activa."""
        self.memory.limpiar_sesion(self.session_id)
        self.historial = [{"role": "system", "content": SYSTEM_PROMPT}]

    def warmup(self, async_bg: bool = False) -> bool:
        """Verifica/espera a que el modelo único termine de cargarse en RAM/VRAM."""
        warmup_fn = getattr(self.client, "warmup_model", None)
        if not callable(warmup_fn):
            return False

        def _do_warmup() -> bool:
            try:
                return bool(warmup_fn(self.model))
            except Exception as exc:
                logger.debug("Warmup omitido: %s", exc)
                return False

        if async_bg:
            threading.Thread(
                target=_do_warmup, daemon=True, name="jasper-warmup"
            ).start()
            return True
        return _do_warmup()

    def _build_static_system_prompt(self) -> str:
        """Prompt de sistema estable (SYSTEM_PROMPT + hechos fijados + contexto diario + regla de ejecución real) para preservar caché KV."""
        pinned = (
            self.memory.listar_hechos_fijados(limite=5)
            if hasattr(self.memory, "listar_hechos_fijados")
            else []
        )
        base = build_system_prompt(
            pinned_facts=pinned,
            include_runtime_context=False,
        )
        daily_ctx = format_daily_runtime_context(workspace_dir=self.config.workspace_dir)
        capabilities = (
            "## CAPACIDADES REALES ACTUALES\n"
            "- Telemetría del equipo: CPU, RAM, disco, procesos, red, ventanas y programas.\n"
            "- Código y archivos: gestión en workspace, búsqueda/análisis de código, sintaxis y Git.\n"
            "- Memoria y seguimiento: memoria persistente de largo plazo y recordatorios.\n"
            "- Correo electrónico (IMAP/SMTP): leer, buscar, guardar borradores y enviar con confirmación.\n"
            "- Vida diaria: tareas, agenda local y calendarios `.ics`.\n"
            "- Visión y hogar: análisis de capturas de pantalla, automatización GUI y domótica local (Home Assistant).\n"
            "- Si te preguntan qué puedes hacer, resume estas capacidades reales en 5 a 7 viñetas breves; "
            "jamás inventes versiones ficticias (como J.A.S.P.E.R.2+, 3+, 5+), ni comandos o herramientas inexistentes."
        )
        execution_rule = (
            "## REGLA DE EJECUCIÓN REAL\n"
            "- Si la consulta requiere estado actual del sistema, correo, agenda/calendario, tareas, archivos o domótica, "
            "emite directamente el `tool_call` correspondiente en lugar de narrar en texto que lo vas a invocar "
            "(nunca escribas 'Procediendo a invocar...' ni 'En revisión vía IMAP...').\n"
            "- Nunca inventes métricas de CPU/RAM/disco ni afirmes que no hay eventos sin haber ejecutado la herramienta en este turno."
        )
        return f"{base}\n\n{daily_ctx}\n\n{capabilities}\n\n{execution_rule}"

    def _build_ephemeral_turn_context(self, user_query: str, voice_mode: bool) -> str:
        """Construye el bloque efímero del turno sin invalidar la caché KV del mensaje #0."""
        q_emb = None
        if self.config.embedding_model:
            q_emb = self.client.embed(user_query, model=self.config.embedding_model)
        pinned_ids = {
            f["id"]
            for f in (
                self.memory.listar_hechos_fijados(limite=5)
                if hasattr(self.memory, "listar_hechos_fijados")
                else []
            )
        }
        relevant_facts = [
            f
            for f in self.memory.buscar_hechos(user_query, query_embedding=q_emb, limite=5)
            if f.get("id") not in pinned_ids
        ]
        episodes = (
            self.memory.buscar_episodios(user_query, limite=2)
            if hasattr(self.memory, "buscar_episodios")
            else []
        )
        upcoming = (
            self.memory.obtener_pendientes_inminentes(hours=2, max_tasks=3)
            if hasattr(self.memory, "obtener_pendientes_inminentes")
            else []
        )
        session = self.memory.obtener_sesion(self.session_id) or {}
        summary = str(session.get("summary") or "")
        return build_turn_context_block(
            workspace_dir=self.config.workspace_dir,
            memory_facts=relevant_facts,
            episodes=episodes,
            session_summary=summary,
            proactive_alerts=[],
            upcoming_items=upcoming,
            voice_mode=voice_mode,
            include_runtime_context=False,
        )

    def _refresh_system_prompt(self, user_query: str = "", voice_mode: bool = False) -> None:
        """Mantiene estable self.historial[0] (KV-cache friendly)."""
        prompt = self._build_static_system_prompt()
        if self.historial and self.historial[0].get("role") == "system":
            if self.historial[0].get("content") != prompt:
                self.historial[0] = {"role": "system", "content": prompt}
        else:
            self.historial.insert(0, {"role": "system", "content": prompt})

    def _podar_contexto_e_imagenes(self) -> None:
        pruned_hist, dropped, removed_imgs = prune_history_tool_safe(
            self.historial,
            max_messages=self.config.max_history_messages,
            max_images=self.config.max_images_in_history,
        )
        self.historial = pruned_hist

        if dropped:
            session = self.memory.obtener_sesion(self.session_id) or {}
            prev_summary = str(session.get("summary") or "")
            new_summary = _build_compact_summary(prev_summary, dropped)
            if new_summary != prev_summary:
                self.memory.actualizar_resumen_sesion(self.session_id, new_summary)

        if removed_imgs:
            cleanup_temp_captures(removed_imgs)

    @staticmethod
    def _count_unresolved_tool_errors(tool_traces: list[dict[str, Any]]) -> int:
        """Cuenta errores de herramienta no seguidos por una ejecución exitosa ni bucles."""
        unresolved = 0
        pending_errors = 0
        for tr in tool_traces:
            status = str(tr.get("status") or "").lower()
            summary_low = str(tr.get("summary") or "").lower()
            if "bucle detectado" in summary_low:
                unresolved += 1
                continue
            if status == "error":
                pending_errors += 1
            elif status == "executed":
                pending_errors = 0
        return unresolved + pending_errors

    def _registrar_log_entrenamiento(
        self,
        entrada_usuario: str,
        turnos_turno: list[dict[str, Any]],
        tuvo_imagen: bool,
        modo_voz: bool,
        model_used: str,
        execution_verified: bool = True,
        unresolved_tool_errors: int = 0,
    ) -> None:
        """Registra turnos redactados (PII-safe, tool_calls-safe) en training/raw_logs.jsonl."""
        mensajes: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": entrada_usuario},
        ]
        for msg in turnos_turno:
            copia: dict[str, Any] = {
                "role": msg.get("role", "assistant"),
                "content": msg.get("content", "") or "",
            }
            if msg.get("tool_calls"):
                copia["tool_calls"] = msg["tool_calls"]
            if msg.get("tool_name"):
                copia["tool_name"] = msg["tool_name"]
            mensajes.append(copia)

        if self.config.redact_pii_in_logs:
            mensajes = redact_obj(mensajes, preserve_tool_args=True)

        registro = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "model": model_used,
            "approved": False,
            "rejected": False,
            "corrected_response": None,
            "has_image": tuvo_imagen,
            "voice_mode": modo_voz,
            "execution_verified": bool(execution_verified),
            "unresolved_tool_errors": int(unresolved_tool_errors),
            "messages": mensajes,
        }
        self.config.raw_logs_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.raw_logs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")

    def _emit(self, event_type: str, payload: dict[str, Any]) -> AgentEvent:
        ev = AgentEvent(type=event_type, session_id=self.session_id, payload=payload)
        self.event_bus.publish(ev)
        return ev

    def procesar_turno_stream(
        self,
        entrada_usuario: str,
        *,
        modo_voz: bool = False,
        image_base64: str | None = None,
        image_path: str | None = None,
        think: bool | None = None,
    ) -> Iterator[AgentEvent]:
        """
        Ejecuta un turno agéntico completo emitiendo eventos incrementales:
        `status`, `thinking`, `token`, `tool_start`, `tool_result`,
        `confirmation_required`, `done`, `error`.
        """
        started = time.monotonic()
        first_token_at: float | None = None
        has_image = bool(image_base64 or image_path)
        active_model = self.model
        effective_think = self.config.think_by_default if think is None else bool(think)
        metrics = TurnMetrics(model=active_model, had_image=has_image, voice_mode=modo_voz)

        yield self._emit("status", {"state": "thinking", "model": active_model, "think": effective_think})

        # Actualizar título automático de la sesión en el primer turno
        if self.memory.contar_mensajes(self.session_id) == 0:
            title = entrada_usuario.strip()[:46] + ("…" if len(entrada_usuario.strip()) > 46 else "")
            if title:
                self.memory.actualizar_titulo_sesion(self.session_id, title)

        self._refresh_system_prompt(entrada_usuario, modo_voz)

        contenido_usuario = entrada_usuario
        user_msg: dict[str, Any] = {"role": "user", "content": contenido_usuario}
        if image_base64:
            user_msg["images"] = [image_base64]
        elif image_path and os.path.exists(image_path):
            user_msg["images"] = [image_path]

        self.historial.append(user_msg)
        self._podar_contexto_e_imagenes()

        # Persistir mensaje de usuario
        self.memory.guardar_mensaje(
            self.session_id, "user", contenido_usuario, has_image=has_image
        )

        # Contexto efímero por turno (no muta self.historial ni invalida caché KV de historial[0])
        ephemeral_ctx = self._build_ephemeral_turn_context(entrada_usuario, modo_voz)
        ephemeral_user_content = (
            f"{contenido_usuario}\n\n[CONTEXTO DEL TURNO — efímero]\n{ephemeral_ctx}\n"
            "(Solo referencia auxiliar; para datos actuales de sistema, correo, agenda o archivos, invoca la herramienta real.)"
            if ephemeral_ctx
            else contenido_usuario
        )

        use_smart = self.config.tool_selection_mode == "smart"
        llm_tools = self.registry.select_tools_for_query(
            entrada_usuario,
            mode=self.config.tool_selection_mode,
            has_image=has_image,
            compact=use_smart,
        )
        turnos_del_ciclo: list[dict[str, Any]] = []
        tool_traces: list[dict[str, Any]] = []
        pending_confirmation: dict[str, Any] | None = None
        all_thinking: list[str] = []
        seen_signatures: dict[str, int] = {}
        final_text = ""

        try:
            for round_idx in range(self.config.max_tool_rounds + 1):
                content_parts: list[str] = []
                round_thinking: list[str] = []
                tool_calls: list[dict[str, Any]] = []

                llm_messages = list(self.historial)
                if ephemeral_ctx:
                    for idx in range(len(llm_messages) - 1, -1, -1):
                        if llm_messages[idx] is user_msg:
                            llm_messages[idx] = {**user_msg, "content": ephemeral_user_content}
                            break

                for chunk in self.client.chat_stream(
                    model=active_model,
                    messages=llm_messages,
                    tools=llm_tools,
                    options={
                        "num_ctx": self.config.num_ctx,
                        "num_predict": self.config.num_predict,
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "top_k": self.config.top_k,
                        "repeat_penalty": self.config.repeat_penalty,
                        "presence_penalty": self.config.presence_penalty,
                    },
                    think=effective_think,
                ):
                    if chunk.thinking:
                        round_thinking.append(chunk.thinking)
                        all_thinking.append(chunk.thinking)
                        yield self._emit("thinking", {"delta": chunk.thinking})
                    if chunk.content:
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                            metrics.ttft_ms = round((first_token_at - started) * 1000.0, 1)
                        content_parts.append(chunk.content)
                        yield self._emit("token", {"delta": chunk.content})
                    if chunk.tool_calls:
                        tool_calls.extend(chunk.tool_calls)
                    if chunk.done:
                        metrics.prompt_tokens += chunk.prompt_eval_count
                        metrics.eval_tokens += chunk.eval_count

                assistant_text = "".join(content_parts).strip()
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_text}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls

                self.historial.append(assistant_msg)
                turnos_del_ciclo.append(assistant_msg)

                if not tool_calls or round_idx >= self.config.max_tool_rounds:
                    final_text = assistant_text or "Operación ejecutada sin salida adicional."
                    break

                metrics.rounds += 1
                self.memory.guardar_mensaje(
                    self.session_id,
                    "assistant",
                    assistant_text,
                    tool_calls=tool_calls,
                    thinking="".join(round_thinking).strip() or None,
                )

                loop_detected = False
                captured_vision_path: str | None = None

                for call in tool_calls:
                    fn = call.get("function") or {}
                    tool_name = str(fn.get("name") or "")
                    tool_args = fn.get("arguments") or {}
                    if not isinstance(tool_args, dict):
                        tool_args = {}

                    signature = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False)}"
                    seen_signatures[signature] = seen_signatures.get(signature, 0) + 1
                    if seen_signatures[signature] >= 3:
                        loop_detected = True
                        resultado = (
                            f"Bucle detectado: '{tool_name}' ya se invocó 3 veces con argumentos idénticos. "
                            "Deteniendo repetición y solicitando diagnóstico directo."
                        )
                        trace_status = "error"
                        tool_duration = 0
                    else:
                        metrics.tool_calls_count += 1
                        yield self._emit(
                            "tool_start",
                            {"name": tool_name, "args": tool_args},
                        )
                        spec = self.registry.get(tool_name)
                        t0 = time.monotonic()
                        ctx = ToolContext(
                            session_id=self.session_id,
                            policy=self.policy,
                            memory=self.memory,
                            llm_client=self.client,
                            config=self.config,
                        )
                        if spec is None:
                            resultado = f"Herramienta no registrada: {tool_name}"
                            trace_status = "error"
                        else:
                            ok_args, err_args = spec.validate_args(tool_args)
                            if not ok_args:
                                resultado = err_args
                                trace_status = "error"
                            else:
                                try:
                                    resultado = str(spec.handler(tool_args, ctx))
                                    if ctx.pending_confirmation is not None:
                                        trace_status = "blocked"
                                        pending_confirmation = ctx.pending_confirmation.to_dict()
                                        yield self._emit(
                                            "confirmation_required",
                                            pending_confirmation,
                                        )
                                    else:
                                        trace_status = "executed"
                                except Exception as exc:
                                    resultado = f"Error ejecutando {tool_name}: {exc}"
                                    trace_status = "error"

                        tool_duration = max(1, int((time.monotonic() - t0) * 1000))

                        # Auditoría para herramientas no bloqueadas (las bloqueadas ya se auditan en PolicyEngine)
                        if trace_status != "blocked":
                            self.memory.registrar_auditoria(
                                session_id=self.session_id,
                                tool_name=tool_name,
                                status=trace_status,
                                args_summary=summarize_args(tool_args),
                                result_summary=resultado[:300],
                                duration_ms=tool_duration,
                                risk_level=spec.risk_level.value if spec else "unknown",
                            )

                        if ctx.captured_image and ctx.captured_image.get("path"):
                            captured_vision_path = str(ctx.captured_image["path"])
                            has_image = True

                    trace_item = {
                        "id": str(uuid.uuid4()),
                        "name": tool_name,
                        "args": tool_args,
                        "status": trace_status,
                        "durationMs": tool_duration,
                        "summary": resultado[:200],
                        "output": {"resultado": resultado},
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    tool_traces.append(trace_item)
                    yield self._emit("tool_result", trace_item)

                    tool_content_for_llm = resultado
                    if not loop_detected:
                        recovery_hint = _build_recovery_hint(
                            tool_name=tool_name,
                            result=resultado,
                            trace_status=trace_status,
                            available_tools=self.registry.names(),
                        )
                        if recovery_hint:
                            tool_content_for_llm = resultado + recovery_hint

                    tool_msg = {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": tool_content_for_llm,
                    }
                    self.historial.append(tool_msg)
                    turnos_del_ciclo.append(tool_msg)
                    self.memory.guardar_mensaje(
                        self.session_id, "tool", resultado, tool_name=tool_name
                    )

                if captured_vision_path and os.path.exists(captured_vision_path):
                    vision_prompt = {
                        "role": "user",
                        "content": (
                            "Analiza la captura adjunta ignorando elementos decorativos y responde con "
                            "[Observación] -> [Diagnóstico] -> [Acción recomendada]."
                        ),
                        "images": [captured_vision_path],
                    }
                    self.historial.append(vision_prompt)
                    self.memory.guardar_mensaje(
                        self.session_id, "user", vision_prompt["content"], has_image=True
                    )
                    self._podar_contexto_e_imagenes()

                if loop_detected:
                    final_text = (
                        "Se interrumpió un bucle repetitivo de herramientas. "
                        "Revisa el último error en las trazas para ajustar los parámetros."
                    )
                    break

        except Exception as exc:
            # Evitar dejar historial en RAM inconsistente si falló sin respuesta
            if self.historial and self.historial[-1].get("role") == "user":
                self.historial.pop()
            err_msg = f"Fallo de inferencia local en llama-server/LLM: {exc}"
            logger.error(err_msg)
            metrics.total_ms = round((time.monotonic() - started) * 1000.0, 1)
            yield self._emit(
                "error",
                {"message": err_msg, "metrics": metrics.to_dict()},
            )
            return

        metrics.total_ms = round((time.monotonic() - started) * 1000.0, 1)
        metrics.finalize_speed()
        thinking_full = "".join(all_thinking).strip()

        self.memory.guardar_mensaje(
            self.session_id,
            "assistant",
            final_text,
            thinking=thinking_full or None,
            metrics=metrics.to_dict(),
        )

        unresolved_errors = self._count_unresolved_tool_errors(tool_traces)
        has_loop = any(
            "bucle detectado" in str(t.get("summary") or "").lower()
            for t in tool_traces
        )
        execution_verified = unresolved_errors == 0 and not has_loop

        if metrics.tool_calls_count >= 2 and pending_confirmation is None:
            unique_tools = list(
                dict.fromkeys(str(t.get("name") or "") for t in tool_traces if t.get("name"))
            )
            ep_title = entrada_usuario.strip()[:80] or "Tarea autónoma completada"
            ep_summary = (
                f"Herramientas: {', '.join(unique_tools[:6])}. "
                f"Resultado: {final_text.strip()[:220]}"
            )
            ep_outcome = "completed" if execution_verified else "partial_error"
            try:
                self.memory.guardar_episodio(
                    session_id=self.session_id,
                    title=ep_title,
                    summary=ep_summary,
                    outcome=ep_outcome,
                    tags=unique_tools[:6],
                )
            except Exception as exc:
                logger.debug("No se pudo guardar episodio automático: %s", exc)

        if self.config.enable_training_logs:
            try:
                self._registrar_log_entrenamiento(
                    entrada_usuario=entrada_usuario,
                    turnos_turno=turnos_del_ciclo,
                    tuvo_imagen=has_image,
                    modo_voz=modo_voz,
                    model_used=active_model,
                    execution_verified=execution_verified,
                    unresolved_tool_errors=unresolved_errors,
                )
            except OSError as exc:
                logger.warning("No se pudo guardar log de entrenamiento: %s", exc)

        yield self._emit(
            "done",
            {
                "reply": final_text,
                "thinking": thinking_full,
                "toolTraces": tool_traces,
                "pendingConfirmation": pending_confirmation,
                "metrics": metrics.to_dict(),
                "model": active_model,
            },
        )

    def procesar_turno(
        self,
        entrada_usuario: str,
        modo_voz: bool = False,
        image_base64: str | None = None,
        image_path: str | None = None,
        think: bool | None = None,
    ) -> TurnResult:
        """Ejecuta un turno completo y devuelve TurnResult estructurado."""
        final_payload: dict[str, Any] = {}
        error_flag = False
        error_msg = ""

        for event in self.procesar_turno_stream(
            entrada_usuario,
            modo_voz=modo_voz,
            image_base64=image_base64,
            image_path=image_path,
            think=think,
        ):
            if event.type == "done":
                final_payload = event.payload
            elif event.type == "error":
                error_flag = True
                error_msg = str(event.payload.get("message") or "Error desconocido")
                final_payload = event.payload

        if error_flag:
            return TurnResult(
                reply=error_msg,
                metrics=final_payload.get("metrics") or {},
                model_used=self.model,
                error=True,
            )

        return TurnResult(
            reply=str(final_payload.get("reply") or ""),
            thinking=str(final_payload.get("thinking") or ""),
            tool_traces=list(final_payload.get("toolTraces") or []),
            pending_confirmation=final_payload.get("pendingConfirmation"),
            metrics=dict(final_payload.get("metrics") or {}),
            model_used=str(final_payload.get("model") or self.model),
            error=False,
        )

    def resolver_confirmacion(
        self, token: str, session_id: str, approved: bool
    ) -> dict[str, Any]:
        """Resuelve una confirmación de seguridad pendiente y registra el resultado en SQLite."""
        outcome = self.policy.resolve_confirmation(token, session_id, approved)
        self.memory.guardar_mensaje(session_id, "assistant", outcome["reply"])
        self._emit(
            "confirmation_resolved",
            {
                "token": token,
                "status": outcome["status"],
                "reply": outcome["reply"],
                "toolTrace": outcome["toolTrace"],
            },
        )
        return outcome
