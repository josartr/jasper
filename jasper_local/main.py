"""Punto de entrada principal de J.A.S.P.E.R. Local (Windows · Ollama qwen3-vl:8b)."""
from __future__ import annotations

import argparse
import sys

from config import CONFIG
from core.brain import JasperBrain
from core.memory import JasperMemory
from modules.voice import VoiceInterface


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="J.A.S.P.E.R. — Agente autónomo multimodal local (Ollama qwen3-vl:8b)"
    )
    parser.add_argument(
        "--modo",
        choices=["texto", "voz"],
        default=CONFIG.default_mode,
        help="Modo de interacción inicial (por defecto según .env).",
    )
    parser.add_argument(
        "--modelo",
        default=CONFIG.model,
        help="Modelo de Ollama a utilizar (ej. qwen3-vl:8b o jasper-qwen3-vl).",
    )
    parser.add_argument(
        "--sesion",
        default="default",
        help="Identificador de sesión persistente en SQLite.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    modo_actual = args.modo

    memory = JasperMemory(CONFIG.db_path)
    brain = JasperBrain(memory=memory, model=args.modelo, session_id=args.sesion)
    voice: VoiceInterface | None = None

    if not brain.verificar_ollama():
        return 1

    print(
        f"En línea. Motor: {args.modelo} | Modo: {modo_actual} | Sesión: {args.sesion}\n"
        "Comandos rápidos: /voz, /texto, /limpiar, /estado, salir\n"
    )

    if modo_actual == "voz":
        voice = VoiceInterface()
        voice.hablar("En línea. Sistemas operativos.")

    try:
        while True:
            usando_voz = False

            if modo_actual == "voz":
                if voice is None:
                    voice = VoiceInterface()
                tecla = input(
                    "\n[Enter = grabar voz | escribe texto directo | /texto | salir]: "
                ).strip()
                if tecla.lower() in ("salir", "exit", "quit"):
                    break
                if tecla == "/texto":
                    modo_actual = "texto"
                    print("J.A.S.P.E.R.: Cambiado a modo texto.")
                    continue
                if tecla == "/limpiar":
                    brain.reiniciar_sesion()
                    print("J.A.S.P.E.R.: Historial de sesión reiniciado.")
                    continue

                if tecla:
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
                if entrada.lower() in ("salir", "exit", "quit"):
                    break
                if entrada == "/voz":
                    modo_actual = "voz"
                    if voice is None:
                        voice = VoiceInterface()
                    print("J.A.S.P.E.R.: Modo voz activado.")
                    voice.hablar("Modo voz operativo.")
                    continue
                if entrada == "/limpiar":
                    brain.reiniciar_sesion()
                    print("J.A.S.P.E.R.: Historial de sesión reiniciado.")
                    continue
                if entrada == "/estado":
                    entrada = "Ejecuta estado_sistema y dame un resumen técnico breve."

            respuesta = brain.procesar_turno(entrada, modo_voz=usando_voz)
            print(f"\nJ.A.S.P.E.R.: {respuesta}")

            if usando_voz and voice is not None:
                voice.hablar(respuesta)

    except KeyboardInterrupt:
        print("\nInterrupción recibida.")
    finally:
        print("J.A.S.P.E.R.: Suspendiendo procesos. Intenta no romper nada mientras estoy fuera.")
        memory.cerrar()

    return 0


if __name__ == "__main__":
    sys.exit(main())
