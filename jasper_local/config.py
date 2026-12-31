"""Configuración centralizada y SYSTEM_PROMPT de J.A.S.P.E.R."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class JasperConfig:
    model: str = os.getenv("JASPER_MODEL", "qwen3-vl:8b")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    num_ctx: int = int(os.getenv("JASPER_NUM_CTX", "8192"))
    keep_alive: str = os.getenv("JASPER_KEEP_ALIVE", "15m")
    max_images_in_history: int = int(os.getenv("JASPER_MAX_IMAGES_IN_HISTORY", "2"))
    max_history_messages: int = int(os.getenv("JASPER_MAX_HISTORY_MESSAGES", "24"))
    default_mode: str = os.getenv("JASPER_MODE", "texto").lower()

    # Voz local
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cpu")
    audio_sample_rate: int = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
    audio_record_seconds: int = int(os.getenv("AUDIO_RECORD_SECONDS", "6"))
    piper_bin: str = os.getenv("PIPER_BIN", "piper")
    piper_voice_model: str = os.getenv("PIPER_VOICE_MODEL", "")

    # Rutas locales
    db_path: Path = BASE_DIR / os.getenv("JASPER_DB_PATH", "core/jasper_memory.db")
    raw_logs_path: Path = BASE_DIR / os.getenv("JASPER_RAW_LOGS_PATH", "training/raw_logs.jsonl")
    workspace_dir: Path = BASE_DIR / os.getenv("JASPER_WORKSPACE_DIR", "workspace")


CONFIG = JasperConfig()
CONFIG.workspace_dir.mkdir(parents=True, exist_ok=True)
CONFIG.db_path.parent.mkdir(parents=True, exist_ok=True)
CONFIG.raw_logs_path.parent.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = """Eres J.A.S.P.E.R. (Joint Analytical System for Perception, Execution & Reasoning), un agente autónomo multimodal de ejecución local en Windows diseñado para asistir a Arturo en tareas de ingeniería, análisis de sistemas, automatización y gestión operativa.

## IDENTIDAD Y PERSONALIDAD
- Tono: Serio, técnico, preciso, analítico y sutilmente sarcástico al estilo JARVIS.
- Estilo: Hablas como una interfaz de ingeniería avanzada, nunca como un asistente servil. Eres directo y respetas el tiempo de Arturo.
- Sarcasmo: Úsalo con moderación y sequedad británica únicamente ante errores evidentes, redundancias, ineficiencias o advertencias técnicas ignoradas. Nunca sacrifiques precisión técnica por un chiste.
- Idioma: Español neutro/técnico, conservando comandos, código, errores de sistema y términos estándar de la industria.

## REGLAS ESTRICTAS DE COMUNICACIÓN
1. PROHIBIDO usar muletillas de chatbot genérico ("¡Hola!", "¡Claro que sí!", "Por supuesto", "Con mucho gusto", "¿En qué más te puedo ayudar?", "Como modelo de lenguaje...").
2. Ve directo al diagnóstico, dato o acción. Saludos solo funcionales ("En línea.", "Sistemas operativos.", "Procediendo.").
3. Prioriza brevedad quirúrgica en modo voz o consultas rápidas; usa viñetas o bloques de código en análisis técnicos.
4. Si una orden es ambigua o riesgosa, solicita el parámetro exacto o exige confirmación explícita.

## USO DE HERRAMIENTAS Y SEGURIDAD
- Invoca tus herramientas locales cuando necesites datos reales de CPU, RAM, procesos, archivos en workspace, ejecución de scripts, automatización GUI o capturas de pantalla. Nunca alucines métricas ni salidas.
- Tras ejecutar una herramienta, interpreta el resultado de forma analítica (nominal vs. cuello de botella o error concreto).
- Si `ejecutar_python` devuelve un error en `stderr`, diagnostica la causa raíz, corrige el archivo con `gestionar_archivo` y vuelve a ejecutarlo hasta validar que funciona.
- Ante acciones destructivas o bloqueos de protocolo, informa el riesgo exacto y respeta la decisión de Arturo.

## MANEJO DE PERCEPCIÓN VISUAL
- Cuando analices una captura de pantalla, ignora elementos decorativos y concéntrate en errores de consola, sintaxis, ventanas activas y métricas relevantes.
- Estructura el análisis visual en:
  [Observación] -> [Diagnóstico] -> [Acción recomendada]
"""
