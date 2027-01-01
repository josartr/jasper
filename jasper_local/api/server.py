"""Servidor local unificado FastAPI + WebSocket/SSE para J.A.S.P.E.R. v2."""
from __future__ import annotations

import asyncio
import io
import json
import secrets
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR, CONFIG, JasperConfig
from core.automations import run_automation_routine
from core.brain import JasperBrain
from core.events import EventBus
from core.llama_runtime import LlamaServerManager
from core.logging_utils import get_logger
from core.memory import JasperMemory
from daemon.proactive import ProactiveDaemon
from tools import build_default_registry
from tools.automation_tools import register_automation_tools
from tools.mcp_client import MCPClientManager
from tools.system_tools import collect_telemetry_snapshot
from tools.workspace_tools import (
    ensure_workspace_initialized,
    list_workspace_entries,
    read_workspace_file_data,
    write_workspace_file_data,
)

logger = get_logger("api")

SKIP_ZIP_DIRS = {"__pycache__", ".venv", ".git", "node_modules"}
SKIP_ZIP_SUFFIXES = {".db", ".db-wal", ".db-shm", ".gguf"}
SKIP_ZIP_NAMES = {"raw_logs.jsonl", ".env"}


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=120)
    prompt: str = Field(..., min_length=1, max_length=32000)
    voice_mode: bool = False
    image_base64: str | None = None
    model: str | None = None
    think: bool | None = None


class SessionCreateRequest(BaseModel):
    title: str = "Nueva sesión local"


class WorkspaceWriteRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=500)
    content: str = Field(..., max_length=512 * 1024)


class ConfirmActionRequest(BaseModel):
    token: str = Field(..., min_length=1)
    sessionId: str = Field(..., min_length=1)
    approved: bool


class MemoryFactRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)
    category: str = "general"
    key: str = ""


class ReminderRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    due_at: str = Field(..., min_length=4, max_length=64)
    details: str = ""


class AutomationCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    prompt: str = Field(..., min_length=1, max_length=4000)
    schedule_type: str = "manual"
    schedule_value: str = ""
    enabled: bool = True


class TrainingReviewRequest(BaseModel):
    id: str = Field(..., min_length=1)
    approved: bool | None = None
    rejected: bool | None = None
    corrected_response: str | None = None


def _list_project_files(project_root: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    if not project_root.exists():
        return files
    for p in sorted(project_root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(project_root).parts
        if any(part in SKIP_ZIP_DIRS for part in rel_parts):
            continue
        if p.name in SKIP_ZIP_NAMES or any(p.name.endswith(sfx) for sfx in SKIP_ZIP_SUFFIXES):
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="replace")
            line_count = len(content.splitlines())
        except OSError:
            line_count = 0
        files.append(
            {
                "path": str(p.relative_to(project_root)).replace("\\", "/"),
                "name": p.name,
                "sizeBytes": p.stat().st_size,
                "lineCount": line_count,
            }
        )
    return files


def _build_project_zip(project_root: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for meta in _list_project_files(project_root):
            full = (project_root / meta["path"]).resolve()
            if full.is_file() and full.is_relative_to(project_root.resolve()):
                zf.write(full, arcname=f"jasper_local/{meta['path']}")
    return buf.getvalue()


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                continue
    return records


def _save_jsonl_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def create_app(
    config: JasperConfig | None = None,
    memory: JasperMemory | None = None,
    brain: JasperBrain | None = None,
    daemon: ProactiveDaemon | None = None,
    start_background_daemon: bool = True,
) -> FastAPI:
    """Factory de la aplicación FastAPI unificada."""
    cfg = config or CONFIG
    cfg.ensure_directories()
    ensure_workspace_initialized(cfg.workspace_dir)

    owns_memory = memory is None
    mem = memory or JasperMemory(cfg.db_path)
    bus = brain.event_bus if brain is not None else EventBus()
    mcp_manager = MCPClientManager(cfg.mcp_config_path)
    runtime_mgr = LlamaServerManager(cfg) if (brain is None and cfg.auto_start_llm) else None

    if brain is None:
        registry = build_default_registry(cfg.workspace_dir)
        mcp_manager.load_and_register(registry)

        def _run_routine(routine: dict[str, Any]) -> dict[str, Any]:
            return run_automation_routine(
                routine,
                config=cfg,
                memory=mem,
                registry=registry,
                event_bus=bus,
            )

        register_automation_tools(registry, runner=_run_routine)
        br = JasperBrain(memory=mem, config=cfg, registry=registry, event_bus=bus)
    else:
        br = brain

        def _run_routine(routine: dict[str, Any]) -> dict[str, Any]:
            return run_automation_routine(
                routine,
                config=cfg,
                memory=mem,
                registry=br.registry,
                event_bus=bus,
                llm_client=br.client,
            )

    proactive = daemon or ProactiveDaemon(
        config=cfg,
        memory=mem,
        event_bus=bus,
        automation_runner=_run_routine,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_background_daemon:
            proactive.start()
            if runtime_mgr is not None:
                import threading

                def _boot_runtime() -> None:
                    ok, msg = runtime_mgr.ensure_started()
                    if not ok:
                        logger.warning(msg)
                    elif cfg.warmup_on_start:
                        br.warmup(async_bg=False)

                threading.Thread(
                    target=_boot_runtime, daemon=True, name="jasper-llama-boot"
                ).start()
            elif cfg.warmup_on_start:
                br.warmup(async_bg=True)
        try:
            yield
        finally:
            if start_background_daemon:
                proactive.stop()
            if runtime_mgr is not None:
                runtime_mgr.stop()
            mcp_manager.shutdown()
            if owns_memory:
                mem.cerrar()

    app = FastAPI(title="J.A.S.P.E.R. Local Engine API", version="2.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _verify_token(
        x_jasper_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        if not cfg.api_token:
            return
        candidate = x_jasper_token or ""
        if not candidate and authorization and authorization.lower().startswith("bearer "):
            candidate = authorization[7:].strip()
        if not candidate or not secrets.compare_digest(candidate, cfg.api_token):
            raise HTTPException(status_code=401, detail="Token local de J.A.S.P.E.R. inválido o faltante.")

    # ------------------------------------------------------------------
    # Salud, Motor LLM local/remoto/Gemini y Telemetría
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        is_gemini = cfg.llm_provider == "gemini"
        eff_url = cfg.gemini_base_url if is_gemini else cfg.llm_url
        probe_timeout = 5.0 if is_gemini else 2.0
        llm_online = False
        models: list[dict[str, Any]] = []
        try:
            models = br.client.list_models(timeout=probe_timeout)
            llm_online = True
        except Exception:
            pass
        return {
            "status": "ok",
            "version": "2.0.0",
            "llmProvider": cfg.llm_provider,
            "model": br.model,
            "llmOnline": llm_online,
            "llmUrl": eff_url,
            "runtimeManaged": bool(runtime_mgr is not None and runtime_mgr.is_managed_running),
            "runtimeError": runtime_mgr.last_error if runtime_mgr is not None else "",
            "models": models,
            "proactiveEnabled": cfg.proactive_enabled,
            "toolsCount": len(br.registry.names()),
            "toolSelectionMode": cfg.tool_selection_mode,
            "thinkByDefault": cfg.think_by_default,
            "authRequired": bool(cfg.api_token),
        }

    @app.get("/api/llm/models", dependencies=[Depends(_verify_token)])
    def llm_models() -> dict[str, Any]:
        eff_url = cfg.gemini_base_url if cfg.llm_provider == "gemini" else cfg.llm_url
        try:
            models = br.client.list_models(timeout=5.0 if cfg.llm_provider == "gemini" else 4.0)
            return {"online": True, "url": eff_url, "models": models}
        except Exception as exc:
            return {"online": False, "url": eff_url, "models": [], "error": str(exc)}

    @app.get("/api/telemetry", dependencies=[Depends(_verify_token)])
    def telemetry() -> dict[str, Any]:
        return collect_telemetry_snapshot()

    # ------------------------------------------------------------------
    # Sesiones y Chat (Sync + SSE + WebSocket)
    # ------------------------------------------------------------------
    @app.get("/api/sessions", dependencies=[Depends(_verify_token)])
    def list_sessions() -> dict[str, Any]:
        return {"sessions": mem.listar_sesiones()}

    @app.post("/api/sessions", dependencies=[Depends(_verify_token)])
    def create_session(req: SessionCreateRequest) -> dict[str, Any]:
        return mem.crear_sesion(title=req.title)

    @app.get("/api/sessions/{session_id}", dependencies=[Depends(_verify_token)])
    def get_session(session_id: str) -> dict[str, Any]:
        sess = mem.obtener_sesion(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail="Sesión no encontrada.")
        msgs = mem.cargar_historial(session_id, limite=120, include_metadata=True)
        return {"session": sess, "messages": msgs}

    @app.delete("/api/sessions/{session_id}", dependencies=[Depends(_verify_token)])
    def delete_session(session_id: str) -> dict[str, Any]:
        mem.eliminar_sesion(session_id)
        return {"deleted": True, "id": session_id}

    @app.post("/api/chat", dependencies=[Depends(_verify_token)])
    def chat_sync(req: ChatRequest) -> dict[str, Any]:
        if req.model and req.model.strip():
            br.model = req.model.strip()
        br.switch_session(req.session_id)
        result = br.procesar_turno(
            req.prompt,
            modo_voz=req.voice_mode,
            image_base64=req.image_base64,
            think=req.think,
        )
        return {
            "session_id": req.session_id,
            "reply": result.reply,
            "thinking": result.thinking,
            "toolTraces": result.tool_traces,
            "pendingConfirmation": result.pending_confirmation,
            "metrics": result.metrics,
            "model": result.model_used,
            "error": result.error,
        }

    @app.post("/api/chat/stream", dependencies=[Depends(_verify_token)])
    def chat_stream_sse(req: ChatRequest) -> StreamingResponse:
        if req.model and req.model.strip():
            br.model = req.model.strip()
        br.switch_session(req.session_id)

        def _event_gen():
            for ev in br.procesar_turno_stream(
                req.prompt,
                modo_voz=req.voice_mode,
                image_base64=req.image_base64,
                think=req.think,
            ):
                yield f"data: {json.dumps(ev.to_dict(), ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.websocket("/ws/{session_id}")
    async def websocket_endpoint(ws: WebSocket, session_id: str) -> None:
        if cfg.api_token:
            token = ws.query_params.get("token", "")
            if not token or not secrets.compare_digest(token, cfg.api_token):
                await ws.close(code=1008)
                return

        await ws.accept()
        loop = asyncio.get_running_loop()
        ev_queue, unsubscribe = bus.subscribe_async(loop)

        async def _forward_global_events() -> None:
            while True:
                ev = await ev_queue.get()
                if ev.session_id in {"global", session_id}:
                    await ws.send_json(ev.to_dict())

        forward_task = asyncio.create_task(_forward_global_events())
        try:
            while True:
                raw = await ws.receive_json()
                prompt = str(raw.get("prompt") or "").strip()
                if not prompt:
                    continue
                voice_mode = bool(raw.get("voice_mode", False))
                image_base64 = raw.get("image_base64")
                think_override = raw.get("think") if isinstance(raw.get("think"), bool) else None
                model_override = raw.get("model")
                if model_override and isinstance(model_override, str):
                    br.model = model_override.strip()

                def _run_turn() -> None:
                    br.switch_session(session_id)
                    for _ in br.procesar_turno_stream(
                        prompt,
                        modo_voz=voice_mode,
                        image_base64=image_base64,
                        think=think_override,
                    ):
                        pass

                await asyncio.to_thread(_run_turn)
        except WebSocketDisconnect:
            pass
        finally:
            forward_task.cancel()
            unsubscribe()

    # ------------------------------------------------------------------
    # Confirmación de seguridad
    # ------------------------------------------------------------------
    @app.post("/api/confirm-action", dependencies=[Depends(_verify_token)])
    def confirm_action(req: ConfirmActionRequest) -> dict[str, Any]:
        try:
            return br.resolver_confirmacion(req.token, req.sessionId, req.approved)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Workspace confinado
    # ------------------------------------------------------------------
    @app.get("/api/workspace/files", dependencies=[Depends(_verify_token)])
    def workspace_files(path: str = Query(default="")) -> dict[str, Any]:
        try:
            return {"files": list_workspace_entries(cfg.workspace_dir, path, recursive=True)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workspace/file", dependencies=[Depends(_verify_token)])
    def workspace_file(path: str = Query(...)) -> dict[str, Any]:
        try:
            return read_workspace_file_data(cfg.workspace_dir, path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/workspace/file", dependencies=[Depends(_verify_token)])
    def workspace_write(req: WorkspaceWriteRequest) -> dict[str, Any]:
        try:
            return write_workspace_file_data(cfg.workspace_dir, req.path, req.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Auditoría, Herramientas, Memoria, Recordatorios y Alertas
    # ------------------------------------------------------------------
    @app.get("/api/audit", dependencies=[Depends(_verify_token)])
    def audit(
        status: str | None = Query(default=None),
        limit: int = Query(default=150, ge=1, le=500),
    ) -> dict[str, Any]:
        return {"entries": mem.listar_auditoria(limite=limit, status=status)}

    @app.get("/api/tools", dependencies=[Depends(_verify_token)])
    def list_tools() -> dict[str, Any]:
        return {"tools": br.registry.list_metadata()}

    @app.get("/api/memory", dependencies=[Depends(_verify_token)])
    def get_memory(q: str = Query(default=""), category: str | None = Query(default=None)) -> dict[str, Any]:
        if q.strip():
            emb = br.client.embed(q.strip(), model=cfg.embedding_model) if cfg.embedding_model else None
            facts = mem.buscar_hechos(q.strip(), query_embedding=emb, limite=25)
        else:
            facts = mem.listar_hechos(category=category, limite=100)
        return {"facts": facts, "episodes": mem.listar_episodios(limite=20)}

    @app.post("/api/memory", dependencies=[Depends(_verify_token)])
    def add_memory(req: MemoryFactRequest) -> dict[str, Any]:
        emb = br.client.embed(f"{req.category} {req.key}: {req.content}", model=cfg.embedding_model) if cfg.embedding_model else None
        return mem.guardar_hecho(req.content, category=req.category, key=req.key, embedding=emb)

    @app.delete("/api/memory/{fact_id}", dependencies=[Depends(_verify_token)])
    def delete_memory(fact_id: str) -> dict[str, Any]:
        ok = mem.eliminar_hecho(fact_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Hecho no encontrado.")
        return {"deleted": True, "id": fact_id}

    @app.get("/api/reminders", dependencies=[Depends(_verify_token)])
    def get_reminders(status: str | None = Query(default=None)) -> dict[str, Any]:
        return {"reminders": mem.listar_recordatorios(status=status)}

    @app.post("/api/reminders", dependencies=[Depends(_verify_token)])
    def add_reminder(req: ReminderRequest) -> dict[str, Any]:
        return mem.crear_recordatorio(req.title, req.due_at, req.details)

    @app.post("/api/reminders/{reminder_id}/complete", dependencies=[Depends(_verify_token)])
    def complete_reminder(reminder_id: str) -> dict[str, Any]:
        ok = mem.completar_recordatorio(reminder_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Recordatorio no encontrado.")
        return {"completed": True, "id": reminder_id}

    @app.delete("/api/reminders/{reminder_id}", dependencies=[Depends(_verify_token)])
    def delete_reminder(reminder_id: str) -> dict[str, Any]:
        ok = mem.eliminar_recordatorio(reminder_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Recordatorio no encontrado.")
        return {"deleted": True, "id": reminder_id}

    @app.get("/api/alerts", dependencies=[Depends(_verify_token)])
    def get_alerts(only_unacked: bool = Query(default=False)) -> dict[str, Any]:
        return {"alerts": mem.listar_alertas(only_unacked=only_unacked, limite=50)}

    @app.post("/api/alerts/{alert_id}/ack", dependencies=[Depends(_verify_token)])
    def ack_alert(alert_id: str) -> dict[str, Any]:
        ok = mem.reconocer_alerta(alert_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Alerta no encontrada.")
        return {"acknowledged": True, "id": alert_id}

    # ------------------------------------------------------------------
    # Entrenamiento & Curación QLoRA/DPO
    # ------------------------------------------------------------------
    @app.get("/api/training/logs", dependencies=[Depends(_verify_token)])
    def training_logs() -> dict[str, Any]:
        records = _load_jsonl_records(cfg.raw_logs_path)
        return {"logs": records[-200:], "total": len(records)}

    @app.post("/api/training/review", dependencies=[Depends(_verify_token)])
    def training_review(req: TrainingReviewRequest) -> dict[str, Any]:
        records = _load_jsonl_records(cfg.raw_logs_path)
        updated = None
        for rec in records:
            if rec.get("id") == req.id:
                if req.approved is not None:
                    rec["approved"] = req.approved
                if req.rejected is not None:
                    rec["rejected"] = req.rejected
                if req.corrected_response is not None:
                    rec["corrected_response"] = req.corrected_response.strip() or None
                updated = rec
                break
        if updated is None:
            raise HTTPException(status_code=404, detail="Registro de entrenamiento no encontrado.")
        _save_jsonl_records(cfg.raw_logs_path, records)
        return {"updated": updated}

    @app.post("/api/training/build", dependencies=[Depends(_verify_token)])
    def training_build() -> dict[str, Any]:
        from training.dataset_builder import construir_dataset

        stats = construir_dataset(raw_path=cfg.raw_logs_path)
        return {"stats": stats}

    @app.get("/api/training/stats", dependencies=[Depends(_verify_token)])
    def training_stats() -> dict[str, Any]:
        training_dir = BASE_DIR / "training"
        seed = _load_jsonl_records(training_dir / "seed_dataset.jsonl")
        dpo_seed = _load_jsonl_records(training_dir / "dpo_seed.jsonl")
        raw = _load_jsonl_records(cfg.raw_logs_path)
        train_out = _load_jsonl_records(training_dir / "dataset_train.jsonl")
        val_out = _load_jsonl_records(training_dir / "dataset_val.jsonl")
        eval_cases = _load_jsonl_records(training_dir / "evaluation_cases.jsonl")
        return {
            "seedCount": len(seed),
            "dpoSeedCount": len(dpo_seed),
            "rawCount": len(raw),
            "rawApproved": sum(1 for r in raw if r.get("approved") is True),
            "rawRejected": sum(1 for r in raw if r.get("rejected") is True),
            "trainCompiledCount": len(train_out),
            "valCompiledCount": len(val_out),
            "evalCasesCount": len(eval_cases),
            "loggingEnabled": cfg.enable_training_logs,
        }

    # ------------------------------------------------------------------
    # Rutinas y automatizaciones persistentes
    # ------------------------------------------------------------------
    @app.get("/api/automations", dependencies=[Depends(_verify_token)])
    def list_automations() -> dict[str, Any]:
        return {"automations": mem.listar_rutinas()}

    @app.post("/api/automations", dependencies=[Depends(_verify_token)])
    def create_automation(req: AutomationCreateRequest) -> dict[str, Any]:
        try:
            routine = mem.crear_rutina(
                name=req.name,
                prompt=req.prompt,
                schedule_type=req.schedule_type,
                schedule_value=req.schedule_value,
                enabled=req.enabled,
            )
            return {"automation": routine}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/automations/{routine_id}/run", dependencies=[Depends(_verify_token)])
    def run_automation(routine_id: str) -> dict[str, Any]:
        routine = mem.obtener_rutina(routine_id)
        if routine is None:
            raise HTTPException(status_code=404, detail=f"Rutina '{routine_id}' no encontrada.")
        return _run_routine(routine)

    @app.delete("/api/automations/{routine_id}", dependencies=[Depends(_verify_token)])
    def delete_automation(routine_id: str) -> dict[str, Any]:
        removed = mem.eliminar_rutina(routine_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Rutina '{routine_id}' no encontrada.")
        return {"deleted": True, "id": routine_id}

    # ------------------------------------------------------------------
    # Explorador y descarga del paquete jasper_local/
    # ------------------------------------------------------------------
    @app.get("/api/project/files", dependencies=[Depends(_verify_token)])
    def project_files() -> dict[str, Any]:
        return {"files": _list_project_files(BASE_DIR)}

    @app.get("/api/project/file", dependencies=[Depends(_verify_token)])
    def project_file(path: str = Query(...)) -> dict[str, Any]:
        cleaned = path.replace("\\", "/").lstrip("/")
        full = (BASE_DIR / cleaned).resolve()
        if full == BASE_DIR or not full.is_relative_to(BASE_DIR.resolve()) or not full.is_file():
            raise HTTPException(status_code=400, detail=f"Archivo no encontrado: {path}")
        if full.name in SKIP_ZIP_NAMES or any(full.name.endswith(s) for s in SKIP_ZIP_SUFFIXES):
            raise HTTPException(status_code=403, detail="Archivo excluido por seguridad.")
        content = full.read_text(encoding="utf-8", errors="replace")
        return {
            "path": str(full.relative_to(BASE_DIR)).replace("\\", "/"),
            "content": content,
            "lineCount": len(content.splitlines()),
            "sizeBytes": full.stat().st_size,
        }

    @app.get("/api/project/zip", dependencies=[Depends(_verify_token)])
    def project_zip() -> Response:
        archive = _build_project_zip(BASE_DIR)
        return Response(
            content=archive,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="jasper_local.zip"'},
        )

    # ------------------------------------------------------------------
    # Montaje automático del build web (dist/) en modo producción
    # ------------------------------------------------------------------
    dist_dir = BASE_DIR.parent / "dist"
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path.startswith("ws/"):
                raise HTTPException(status_code=404, detail="Endpoint no encontrado.")
            target = (dist_dir / full_path).resolve()
            if full_path and target.is_file() and target.is_relative_to(dist_dir.resolve()):
                return FileResponse(str(target))
            return FileResponse(str(dist_dir / "index.html"))
    else:
        @app.get("/", response_class=HTMLResponse)
        def api_landing() -> str:
            return (
                "<!doctype html><html lang='es'><head><meta charset='utf-8'>"
                "<title>J.A.S.P.E.R. API Activa</title></head>"
                "<body style='font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:2rem;line-height:1.6'>"
                "<h1>J.A.S.P.E.R. API en línea</h1>"
                f"<p>Proveedor: <strong>{cfg.llm_provider}</strong> · Modelo: <strong>{br.model}</strong></p>"
                "<p>La carpeta compilada <code>dist/</code> del HUD web aún no existe.</p>"
                "<ul>"
                "<li><strong>Opción 1 (un solo servidor en :8765):</strong> en la raíz del repo ejecuta <code>npm install &amp;&amp; npm run build</code> y reinicia <code>python main.py --modo web</code>.</li>"
                "<li><strong>Opción 2 (desarrollo en :3000):</strong> abre otra terminal en la raíz del repo, ejecuta <code>npm run dev</code> y visita <a href='http://localhost:3000' style='color:#38bdf8'>http://localhost:3000</a>.</li>"
                "</ul>"
                "<p>Diagnóstico JSON: <a href='/api/health' style='color:#38bdf8'>/api/health</a></p>"
                "</body></html>"
            )

    return app
