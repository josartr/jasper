"""Punto de entrada unificado de J.A.S.P.E.R. v2 (CLI, Voz, Hands-Free y Web HUD API)."""
from __future__ import annotations

import argparse
import sys

from config import CONFIG
from core.brain import JasperBrain
from core.events import AgentEvent, EventBus
from core.llama_runtime import LlamaServerManager
from core.logging_utils import setup_logging
from core.memory import JasperMemory
from core.policy import ConfirmationRequest, PolicyEngine
from daemon.proactive import ProactiveDaemon
from modules.voice import VoiceInterface, split_complete_sentences
from tools import build_default_registry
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
    daemon = ProactiveDaemon(config=CONFIG, memory=memory, event_bus=event_bus)
    voice: VoiceInterface | None = None

    def _on_proactive(event: AgentEvent) -> None:
        if event.type == "proactive_alert":
            sev = str(event.payload.get("severity", "info")).upper()
            msg = event.payload.get("message", "")
            print(f"\n  [ALERTA PROACTIVA · {sev}] {msg}")

    event_bus.subscribe(_on_proactive)

    ok_rt, rt_msg = runtime_mgr.ensure_started()
    if not ok_rt:
        print(f"J.A.S.P.E.R.: {rt_msg}")
        runtime_mgr.stop()
        memory.cerrar()
        mcp_manager.shutdown()
        return 1
    print(f"Motor local: {rt_msg}")

    if not brain.verificar_llm():
        runtime_mgr.stop()
        memory.cerrar()
        mcp_manager.shutdown()
        return 1

    if CONFIG.warmup_on_start:
        brain.warmup(async_bg=True)

    daemon.start()
    think_activo = CONFIG.think_by_default
    print(
        f"En línea. Modelo: {args.modelo} | Modo: {modo_actual} | Sesión: {args.sesion} | "
        f"Tools: {len(registry.names())} ({CONFIG.tool_selection_mode}, MCP: {mcp_count}) | "
        f"Think: {'on' if think_activo else 'off'}\n"
        "Comandos: /voz, /handsfree, /texto, /profundo, /estado, /memoria, /recordatorios, /tools, /limpiar, salir\n"
    )

    if modo_actual in {"voz", "handsfree"}:
        voice = VoiceInterface()
        voice.hablar("En línea. Sistemas operativos.")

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
                elif tecla:
                    entrada = tecla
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
                elif entrada == "/estado":
                    entrada = "Ejecuta estado_sistema y dame un resumen técnico breve."
                elif entrada == "/memoria":
                    facts = memory.listar_hechos(limite=15)
                    print(f"\n[Memoria persistente: {len(facts)} hechos]")
                    for f in facts:
                        print(f"  - [{f['category']}] {f['content']}")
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
            print("\nJ.A.S.P.E.R.: ", end="", flush=True)
            tts_buffer = ""
            effective_think = think_activo if turno_think is None else turno_think
            for event in brain.procesar_turno_stream(
                entrada,
                modo_voz=usando_voz,
                think=effective_think,
            ):
                if event.type == "token":
                    delta = str(event.payload.get("delta") or "")
                    print(delta, end="", flush=True)
                    if usando_voz and voice is not None:
                        tts_buffer += delta
                        ready, tts_buffer = split_complete_sentences(tts_buffer)
                        for sentence in ready:
                            voice.hablar_oracion(sentence)
                elif event.type == "tool_start":
                    print(
                        f"\n  [tool :: {event.payload.get('name')}({event.payload.get('args')})]",
                        flush=True,
                    )
                elif event.type == "error":
                    print(f"\n{event.payload.get('message')}", flush=True)
                elif event.type == "done":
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
