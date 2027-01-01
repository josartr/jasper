"""Punto de entrada unificado de J.A.S.P.E.R. v2 (CLI, Voz, Hands-Free y Web HUD API)."""
from __future__ import annotations

import argparse
import sys

from config import CONFIG
from core.automations import run_automation_routine
from core.brain import JasperBrain
from core.events import AgentEvent, EventBus
from core.llama_runtime import LlamaServerManager
from core.logging_utils import setup_logging
from core.memory import JasperMemory
from core.policy import ConfirmationRequest, PolicyEngine
from daemon.proactive import ProactiveDaemon
from modules.voice import (
    VoiceInterface,
    build_presence_greeting,
    is_quiet_hours,
    split_complete_sentences,
)
from tools import build_default_registry
from tools.automation_tools import register_automation_tools
from tools.mcp_client import MCPClientManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="J.A.S.P.E.R. v2 — Agente autónomo multimodal local (llama.cpp)"
    )
    parser.add_argument(
        "--modo",
        choices=["texto", "voz", "handsfree", "web"],
        default=CONFIG.default_mode,
        help="Modo de ejecución: texto, voz, handsfree o web (FastAPI + HUD).",
    )
    parser.add_argument(
        "--modelo",
        default=CONFIG.model,
        help="Alias del modelo local en llama-server (ej. jasper-qwen3-vl).",
    )
    parser.add_argument(
        "--sesion",
        default="default",
        help="Identificador de sesión persistente en SQLite.",
    )
    parser.add_argument("--host", default=CONFIG.api_host, help="Host para modo web.")
    parser.add_argument("--port", type=int, default=CONFIG.api_port, help="Puerto para modo web.")
    return parser.parse_args()


def _cli_confirmer(req: ConfirmationRequest) -> bool:
    print("\n[PROTOCOLO DE SEGURIDAD :: CONFIRMACIÓN REQUERIDA]")
    print(f"  Acción  : {req.actionLabel}")
    print(f"  Riesgo  : {req.riskLevel.upper()} — {req.riskSummary}")
    if req.affectedFiles:
        print(f"  Archivos: {len(req.affectedFiles)}")
    resp = input("  Escribe 'CONFIRMAR' para ejecutar: ").strip()
    return resp == "CONFIRMAR"


def _run_web_server(host: str, port: int) -> int:
    import uvicorn

    from api.server import create_app

    print(f"En línea. J.A.S.P.E.R. Web API en http://{host}:{port}")
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level=CONFIG.log_level.lower())
    return 0


def _run_interactive(args: argparse.Namespace) -> int:
    modo_actual = args.modo
    memory = JasperMemory(CONFIG.db_path)
    event_bus = EventBus()
    policy = PolicyEngine(
        audit_callback=memory.registrar_auditoria,
        interactive_confirmer=_cli_confirmer,
    )
    registry = build_default_registry(CONFIG.workspace_dir)
    mcp_manager = MCPClientManager(CONFIG.mcp_config_path)
    mcp_count = mcp_manager.load_and_register(registry)

    def _run_routine(routine: dict) -> dict:
        return run_automation_routine(
            routine,
            config=CONFIG,
            memory=memory,
            registry=registry,
            event_bus=event_bus,
        )

    register_automation_tools(registry, runner=_run_routine)
    runtime_mgr = LlamaServerManager(CONFIG)

    brain = JasperBrain(
        memory=memory,
        config=CONFIG,
        policy=policy,
        registry=registry,
        event_bus=event_bus,
        model=args.modelo,
        session_id=args.sesion,
    )
    daemon = ProactiveDaemon(
        config=CONFIG,
        memory=memory,
        event_bus=event_bus,
        automation_runner=_run_routine,
    )
    voice: VoiceInterface | None = None

    def _on_proactive(event: AgentEvent) -> None:
        if event.type == "proactive_alert":
            sev = str(event.payload.get("severity", "info")).upper()
            msg = str(event.payload.get("message", ""))
            print(f"\n  [ALERTA PROACTIVA · {sev}] {msg}")
            if (
                CONFIG.presence_enabled
                and CONFIG.presence_speak_alerts
                and voice is not None
                and modo_actual in {"voz", "handsfree"}
                and (sev == "CRITICAL" or not is_quiet_hours(CONFIG.presence_quiet_hours))
            ):
                voice.play_earcon("alert")
                voice.hablar_oracion(msg)

    event_bus.subscribe(_on_proactive)

    ok_rt, rt_msg = runtime_mgr.ensure_started()
    if not ok_rt:
        print(f"J.A.S.P.E.R.: {rt_msg}")
        runtime_mgr.stop()
        memory.cerrar()
        mcp_manager.shutdown()
        return 1
    print(f"Motor LLM: {rt_msg}")

    if not brain.verificar_llm():
        runtime_mgr.stop()
        memory.cerrar()
        mcp_manager.shutdown()
        return 1

    if CONFIG.warmup_on_start:
        brain.warmup(async_bg=True)

    daemon.start()
    think_activo = CONFIG.think_by_default
    greeting = build_presence_greeting(memory) if CONFIG.presence_enabled else "En línea. Sistemas operativos."
    tip_voz = (
        "Tip: escribe /voz o /handsfree para hablar por micrófono.\n"
        if modo_actual == "texto"
        else ""
    )
    print(
        f"{greeting}\n"
        f"Proveedor: {CONFIG.llm_provider} | Modelo: {args.modelo} | Modo: {modo_actual} | Sesión: {args.sesion} | "
        f"Tools: {len(registry.names())} ({CONFIG.tool_selection_mode}, MCP: {mcp_count}) | "
        f"Think: {'on' if think_activo else 'off'} | Voz DSP: {CONFIG.voice_profile}\n"
        "Comandos: /voz, /handsfree, /texto, /profundo, /rutinas, /estado, /memoria, /fijar <texto>, /presencia, /recordatorios, /tools, /limpiar, salir\n"
        f"{tip_voz}"
    )

    if modo_actual in {"voz", "handsfree"}:
        voice = VoiceInterface()
        print(f"Voz activa: motor={voice._tts.active_engine} | perfil={CONFIG.voice_profile}")
        voice.play_earcon("startup")
        voice.hablar(greeting)

    try:
        while True:
            usando_voz = False
            turno_think: bool | None = None
            if modo_actual == "handsfree":
                if voice is None:
                    voice = VoiceInterface()
                print(f"\n[Hands-free activo · di '{CONFIG.voice_wake_word}' o Ctrl+C para salir]")
                resto = voice.esperar_activacion(CONFIG.voice_wake_word)
                if resto:
                    entrada = resto
                else:
                    voice.hablar("¿Orden?")
                    entrada = voice.escuchar().strip()
                if not entrada:
                    continue
                usando_voz = True
                print(f"Arturo [Voz]: {entrada}")
            elif modo_actual == "voz":
                if voice is None:
                    voice = VoiceInterface()
                tecla = input(
                    "\n[Enter = grabar voz | escribe texto | /texto | /handsfree | salir]: "
                ).strip()
                if tecla.lower() in {"salir", "exit", "quit"}:
                    break
                if tecla == "/texto":
                    modo_actual = "texto"
                    print("J.A.S.P.E.R.: Cambiado a modo texto.")
                    continue
                if tecla == "/handsfree":
                    modo_actual = "handsfree"
                    print("J.A.S.P.E.R.: Modo hands-free activado.")
                    continue
                if tecla == "/limpiar":
                    brain.reiniciar_sesion()
                    print("J.A.S.P.E.R.: Historial de sesión reiniciado.")
                    continue
                if tecla == "/profundo":
                    think_activo = not think_activo
                    print(f"J.A.S.P.E.R.: Razonamiento profundo {'activado' if think_activo else 'desactivado'}.")
                    continue
                if tecla.startswith("/profundo "):
                    entrada = tecla[len("/profundo ") :].strip()
                    if not entrada:
                        continue
                    turno_think = True
                    usando_voz = True
                elif tecla == "/rutinas":
                    rutinas = memory.listar_rutinas()
                    print(f"\n[Rutinas: {len(rutinas)}]")
                    for r in rutinas:
                        estado = "ON" if r["enabled"] else "OFF"
                        sched = f"{r['schedule_type']} {r['schedule_value']}".strip()
                        print(f"  - [{estado}] {r['name']} ({sched}) · último: {r['last_status'] or 'nunca'}")
                    continue
                elif tecla.startswith("/rutinas ejecutar "):
                    target = tecla[len("/rutinas ejecutar ") :].strip()
                    routine = memory.obtener_rutina(target)
                    if routine is None:
                        print(f"J.A.S.P.E.R.: Rutina '{target}' no encontrada.")
                    else:
                        print(f"J.A.S.P.E.R.: Ejecutando rutina '{routine['name']}'...")
                        res = _run_routine(routine)
                        print(f"  [{res['status']}] {res['summary']}")
                    continue
                elif tecla:
                    entrada = tecla
                    usando_voz = True
                else:
                    entrada = voice.escuchar().strip()
                    if not entrada:
                        print("J.A.S.P.E.R.: No se detectó voz inteligible.")
                        continue
                    usando_voz = True
                    print(f"Arturo [Voz]: {entrada}")
            else:
                entrada = input("\nArturo: ").strip()
                if not entrada:
                    continue
                if entrada.lower() in {"salir", "exit", "quit"}:
                    break
                if entrada == "/voz":
                    modo_actual = "voz"
                    if voice is None:
                        voice = VoiceInterface()
                    print("J.A.S.P.E.R.: Modo voz activado.")
                    voice.play_earcon("wake")
                    voice.hablar("Modo voz operativo.")
                    continue
                if entrada == "/handsfree":
                    modo_actual = "handsfree"
                    if voice is None:
                        voice = VoiceInterface()
                    print("J.A.S.P.E.R.: Modo hands-free activado.")
                    continue
                if entrada == "/limpiar":
                    brain.reiniciar_sesion()
                    print("J.A.S.P.E.R.: Historial de sesión reiniciado.")
                    continue
                if entrada == "/profundo":
                    think_activo = not think_activo
                    print(f"J.A.S.P.E.R.: Razonamiento profundo {'activado' if think_activo else 'desactivado'}.")
                    continue
                if entrada.startswith("/profundo "):
                    entrada = entrada[len("/profundo ") :].strip()
                    if not entrada:
                        continue
                    turno_think = True
                elif entrada == "/rutinas":
                    rutinas = memory.listar_rutinas()
                    print(f"\n[Rutinas: {len(rutinas)}]")
                    for r in rutinas:
                        estado = "ON" if r["enabled"] else "OFF"
                        sched = f"{r['schedule_type']} {r['schedule_value']}".strip()
                        print(f"  - [{estado}] {r['name']} ({sched}) · último: {r['last_status'] or 'nunca'}")
                    continue
                elif entrada.startswith("/rutinas ejecutar "):
                    target = entrada[len("/rutinas ejecutar ") :].strip()
                    routine = memory.obtener_rutina(target)
                    if routine is None:
                        print(f"J.A.S.P.E.R.: Rutina '{target}' no encontrada.")
                    else:
                        print(f"J.A.S.P.E.R.: Ejecutando rutina '{routine['name']}'...")
                        res = _run_routine(routine)
                        print(f"  [{res['status']}] {res['summary']}")
                    continue
                elif entrada.startswith("/fijar "):
                    texto_pin = entrada[len("/fijar ") :].strip()
                    if texto_pin:
                        fact = memory.guardar_hecho(
                            content=texto_pin,
                            category="perfil",
                            source="user",
                            pinned=True,
                        )
                        print(f"J.A.S.P.E.R.: Hecho fijado en perfil núcleo [{fact['id'][:8]}].")
                    continue
                elif entrada == "/presencia":
                    estado_silencio = "sí" if is_quiet_hours(CONFIG.presence_quiet_hours) else "no"
                    print(
                        f"\n[Presencia J.A.S.P.E.R.]\n"
                        f"  Perfil voz  : {CONFIG.voice_profile} (DSP={'on' if CONFIG.voice_postprocess else 'off'}, earcons={'on' if CONFIG.voice_earcons else 'off'})\n"
                        f"  Alertas voz : {'on' if CONFIG.presence_speak_alerts else 'off'} | Horario silencio: {CONFIG.presence_quiet_hours or 'desactivado'} (activo ahora: {estado_silencio})\n"
                        f"  Saludo      : {build_presence_greeting(memory)}"
                    )
                    continue
                elif entrada == "/estado":
                    entrada = "Ejecuta estado_sistema y dame un resumen técnico breve."
                elif entrada == "/memoria":
                    pinned = memory.listar_hechos_fijados(limite=10)
                    facts = memory.listar_hechos(limite=15)
                    episodes = memory.listar_episodios(limite=5)
                    print(f"\n[Perfil fijado: {len(pinned)} | Hechos activos: {len(facts)} | Episodios recientes: {len(episodes)}]")
                    for f in pinned:
                        print(f"  * [FIJADO · {f['category']}] {f['content']}")
                    for f in facts:
                        if not f.get("pinned"):
                            print(f"  - [{f['category']}] {f['content']}")
                    for ep in episodes:
                        print(f"  # ({ep['outcome']}) {ep['title']}")
                    continue
                elif entrada == "/recordatorios":
                    rems = memory.listar_recordatorios()
                    print(f"\n[Recordatorios: {len(rems)}]")
                    for r in rems:
                        print(f"  - ({r['status']}) {r['due_at']} · {r['title']}")
                    continue
                elif entrada == "/tools":
                    print(f"\n[Herramientas registradas: {len(registry.names())}]")
                    for t in registry.list_metadata():
                        print(f"  - {t['name']} [{t['riskLevel']}] ({t['source']})")
                    continue

            # Streaming en consola y síntesis TTS frase por frase en modo voz
            waiting_banner = True
            thinking_shown = False
            thinking_count = 0
            received_token = False
            print("\nJ.A.S.P.E.R.: [procesando...]", end="", flush=True)
            tts_buffer = ""
            effective_think = think_activo if turno_think is None else turno_think
            for event in brain.procesar_turno_stream(
                entrada,
                modo_voz=usando_voz,
                think=effective_think,
            ):
                if event.type == "thinking":
                    if waiting_banner:
                        thinking_count += 1
                        if not thinking_shown:
                            print("\rJ.A.S.P.E.R.: [pensando...]", end="", flush=True)
                            thinking_shown = True
                        elif thinking_count % 15 == 0:
                            print(".", end="", flush=True)
                elif event.type == "token":
                    if waiting_banner:
                        pad = " " * (20 + (thinking_count // 15))
                        print(f"\rJ.A.S.P.E.R.: {pad}\rJ.A.S.P.E.R.: ", end="", flush=True)
                        waiting_banner = False
                    received_token = True
                    delta = str(event.payload.get("delta") or "")
                    print(delta, end="", flush=True)
                    if usando_voz and voice is not None:
                        tts_buffer += delta
                        ready, tts_buffer = split_complete_sentences(tts_buffer)
                        for sentence in ready:
                            voice.hablar_oracion(sentence)
                elif event.type == "tool_start":
                    if waiting_banner:
                        pad = " " * (20 + (thinking_count // 15))
                        print(f"\rJ.A.S.P.E.R.: {pad}\rJ.A.S.P.E.R.: ", end="", flush=True)
                        waiting_banner = False
                    print(
                        f"\n  [tool :: {event.payload.get('name')}({event.payload.get('args')})]",
                        flush=True,
                    )
                elif event.type == "error":
                    if waiting_banner:
                        pad = " " * (20 + (thinking_count // 15))
                        print(f"\rJ.A.S.P.E.R.: {pad}\rJ.A.S.P.E.R.: ", end="", flush=True)
                        waiting_banner = False
                    print(f"\n{event.payload.get('message')}", flush=True)
                elif event.type == "done":
                    if waiting_banner:
                        pad = " " * (20 + (thinking_count // 15))
                        print(f"\rJ.A.S.P.E.R.: {pad}\rJ.A.S.P.E.R.: ", end="", flush=True)
                        waiting_banner = False
                    if not received_token:
                        reply = str(event.payload.get("reply") or "").strip()
                        if reply:
                            print(reply, end="", flush=True)
                    metrics = event.payload.get("metrics") or {}
                    tps = metrics.get("tokens_per_sec") or 0
                    total_ms = metrics.get("total_ms") or 0
                    print(f"\n  [{total_ms:.0f} ms | {tps} tok/s]", flush=True)

            if usando_voz and voice is not None and tts_buffer.strip():
                voice.hablar_oracion(tts_buffer.strip())

    except KeyboardInterrupt:
        print("\nInterrupción recibida.")
    finally:
        daemon.stop()
        if voice is not None:
            voice.cerrar()
        runtime_mgr.stop()
        mcp_manager.shutdown()
        memory.cerrar()
        print("J.A.S.P.E.R.: Suspendiendo procesos. Intenta no romper nada mientras estoy fuera.")

    return 0


def main() -> int:
    setup_logging(CONFIG.log_level, CONFIG.log_json)
    args = parse_args()
    if args.modo == "web":
        return _run_web_server(args.host, args.port)
    return _run_interactive(args)


if __name__ == "__main__":
    sys.exit(main())
