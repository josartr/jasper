"""Núcleo multimodal de razonamiento, tool calling y recolección pasiva QLoRA."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Callable

import ollama

from config import CONFIG, SYSTEM_PROMPT
from core.memory import JasperMemory
from modules.tools_windows import (
    abrir_programa,
    accion_gui,
    cerrar_programa,
    ejecutar_python,
    estado_sistema,
    gestionar_archivo,
)
from modules.vision import capturar_pantalla


class JasperBrain:
    """Orquesta Ollama (qwen3-vl:8b), bucle de herramientas, contexto visual y logs QLoRA."""

    def __init__(
        self,
        memory: JasperMemory,
        model: str | None = None,
        session_id: str = "default",
    ) -> None:
        self.memory = memory
        self.model = model or CONFIG.model
        self.session_id = session_id
        self.client = ollama.Client(host=CONFIG.ollama_host)

        self.tool_functions: list[Callable[..., Any]] = [
            estado_sistema,
            abrir_programa,
            cerrar_programa,
            gestionar_archivo,
            ejecutar_python,
            accion_gui,
            capturar_pantalla,
        ]
        self.tool_registry: dict[str, Callable[..., Any]] = {
            fn.__name__: fn for fn in self.tool_functions
        }

        self.historial: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self.historial.extend(
            self.memory.cargar_historial(session_id, limite=CONFIG.max_history_messages)
        )

    def verificar_ollama(self) -> bool:
        """Verifica conexión con Ollama local y disponibilidad del modelo configurado."""
        try:
            respuesta = self.client.list()
            modelos = [m.model for m in getattr(respuesta, "models", [])]
            if any(self.model == m or m.startswith(f"{self.model}:") for m in modelos):
                return True
            print(f"J.A.S.P.E.R.: Modelo '{self.model}' no está instalado en Ollama.")
            print(f"Ejecuta en PowerShell: ollama pull {self.model}")
            return False
        except Exception as exc:
            print(
                f"J.A.S.P.E.R.: Ollama no responde en {CONFIG.ollama_host} ({exc}). "
                "Inicia Ollama y reintenta."
            )
            return False

    def reiniciar_sesion(self) -> None:
        """Limpia el historial en RAM y en SQLite para la sesión actual."""
        self.memory.limpiar_sesion(self.session_id)
        self.historial = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _podar_contexto_e_imagenes(self) -> None:
        """
        Mantiene el system prompt + últimos N mensajes y conserva como máximo
        CONFIG.max_images_in_history (2) imágenes en el historial para no saturar
        24 GB de RAM ni la ventana num_ctx=8192.
        """
        if len(self.historial) > CONFIG.max_history_messages + 1:
            self.historial = [
                self.historial[0],
                *self.historial[-CONFIG.max_history_messages :],
            ]

        indices_con_imagen = [
            idx
            for idx, msg in enumerate(self.historial)
            if isinstance(msg.get("images"), list) and len(msg["images"]) > 0
        ]

        excedente = len(indices_con_imagen) - CONFIG.max_images_in_history
        if excedente > 0:
            for idx in indices_con_imagen[:excedente]:
                rutas_viejas = self.historial[idx].pop("images", [])
                for ruta in rutas_viejas:
                    if isinstance(ruta, str) and os.path.exists(ruta):
                        try:
                            os.remove(ruta)
                        except OSError:
                            pass

    def _registrar_log_entrenamiento(
        self,
        entrada_usuario: str,
        turnos_turno: list[dict[str, Any]],
        tuvo_imagen: bool,
        modo_voz: bool,
    ) -> None:
        """Guarda turnos exitosos en training/raw_logs.jsonl para futuros ciclos QLoRA."""
        mensajes_limpios: list[dict[str, Any]] = [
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
            mensajes_limpios.append(copia)

        registro = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "model": self.model,
            "approved": False,
            "has_image": tuvo_imagen,
            "voice_mode": modo_voz,
            "messages": mensajes_limpios,
        }
        with open(CONFIG.raw_logs_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")

    def _normalizar_tool_calls(self, raw_calls: Any) -> list[dict[str, Any]]:
        normalizados: list[dict[str, Any]] = []
        for call in raw_calls or []:
            if hasattr(call, "model_dump"):
                normalizados.append(call.model_dump(exclude_none=True))
            elif isinstance(call, dict):
                normalizados.append(call)
        return normalizados

    def procesar_turno(self, entrada_usuario: str, modo_voz: bool = False) -> str:
        """Ejecuta un turno completo con bucle de tool calling, visión y logging."""
        contenido_usuario = (
            f"[MODO VOZ: prioriza brevedad directa para TTS] {entrada_usuario}"
            if modo_voz
            else entrada_usuario
        )

        self.historial.append({"role": "user", "content": contenido_usuario})
        self.memory.guardar_mensaje(self.session_id, "user", contenido_usuario)
        self._podar_contexto_e_imagenes()

        turnos_del_ciclo: list[dict[str, Any]] = []
        tuvo_imagen = False

        try:
            respuesta = self.client.chat(
                model=self.model,
                messages=self.historial,
                tools=self.tool_functions,
                keep_alive=CONFIG.keep_alive,
                options={
                    "num_ctx": CONFIG.num_ctx,
                    "temperature": 0.25,
                },
            )
        except Exception as exc:
            return f"Fallo de inferencia local en Ollama: {exc}"

        mensaje = respuesta.message
        msg_dict = mensaje.model_dump(exclude_none=True)
        self.historial.append(msg_dict)
        turnos_del_ciclo.append(msg_dict)

        rondas = 0
        while getattr(mensaje, "tool_calls", None) and rondas < 6:
            rondas += 1
            calls_norm = self._normalizar_tool_calls(mensaje.tool_calls)
            self.memory.guardar_mensaje(
                self.session_id,
                "assistant",
                msg_dict.get("content", "") or "",
                tool_calls=calls_norm,
            )

            ruta_imagen_capturada: str | None = None

            for call in mensaje.tool_calls:
                nombre_fn = call.function.name
                argumentos = call.function.arguments or {}
                if isinstance(argumentos, str):
                    try:
                        argumentos = json.loads(argumentos)
                    except json.JSONDecodeError:
                        argumentos = {}

                print(f"  [J.A.S.P.E.R. :: {nombre_fn}({argumentos})]")
                funcion = self.tool_registry.get(nombre_fn)

                if funcion is None:
                    resultado = f"Herramienta no registrada: {nombre_fn}"
                else:
                    try:
                        resultado = str(funcion(**argumentos))
                    except Exception as exc:
                        resultado = f"Error ejecutando {nombre_fn}: {exc}"

                if (
                    nombre_fn == "capturar_pantalla"
                    and resultado
                    and os.path.exists(resultado)
                ):
                    ruta_imagen_capturada = resultado
                    tuvo_imagen = True
                    resultado = (
                        "Captura de pantalla almacenada en buffer visual optimizado. "
                        "Analiza la imagen adjunta."
                    )

                tool_msg = {
                    "role": "tool",
                    "tool_name": nombre_fn,
                    "content": resultado,
                }
                self.historial.append(tool_msg)
                turnos_del_ciclo.append(tool_msg)
                self.memory.guardar_mensaje(
                    self.session_id,
                    "tool",
                    resultado,
                    tool_name=nombre_fn,
                )

            if ruta_imagen_capturada:
                vision_prompt = {
                    "role": "user",
                    "content": (
                        "Analiza la captura adjunta ignorando elementos decorativos y responde con "
                        "[Observación] -> [Diagnóstico] -> [Acción recomendada]."
                    ),
                    "images": [ruta_imagen_capturada],
                }
                self.historial.append(vision_prompt)
                self.memory.guardar_mensaje(
                    self.session_id,
                    "user",
                    vision_prompt["content"],
                    has_image=True,
                )
                self._podar_contexto_e_imagenes()

            try:
                respuesta = self.client.chat(
                    model=self.model,
                    messages=self.historial,
                    tools=self.tool_functions,
                    keep_alive=CONFIG.keep_alive,
                    options={
                        "num_ctx": CONFIG.num_ctx,
                        "temperature": 0.25,
                    },
                )
            except Exception as exc:
                return f"Fallo en continuación de herramientas con Ollama: {exc}"

            mensaje = respuesta.message
            msg_dict = mensaje.model_dump(exclude_none=True)
            self.historial.append(msg_dict)
            turnos_del_ciclo.append(msg_dict)

        texto_final = (mensaje.content or "").strip() or "Operación ejecutada sin salida adicional."
        self.memory.guardar_mensaje(self.session_id, "assistant", texto_final)

        if CONFIG.enable_training_logs:
            try:
                self._registrar_log_entrenamiento(
                    entrada_usuario=entrada_usuario,
                    turnos_turno=turnos_del_ciclo,
                    tuvo_imagen=tuvo_imagen,
                    modo_voz=modo_voz,
                )
            except OSError as exc:
                print(f"[AVISO] No se pudo guardar el turno para revisión de entrenamiento: {exc}")

        return texto_final
