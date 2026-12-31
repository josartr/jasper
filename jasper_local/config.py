"""Configuración centralizada y SYSTEM_PROMPT de J.A.S.P.E.R."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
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
    enable_training_logs: bool = os.getenv("JASPER_ENABLE_TRAINING_LOGS", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    allow_python_execution: bool = os.getenv("JASPER_ALLOW_PYTHON_EXECUTION", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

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

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("JASPER_MODEL no puede estar vacío.")
        try:
            parsed_host = urlsplit(self.ollama_host)
            port = parsed_host.port
        except ValueError as exc:
            raise ValueError("OLLAMA_HOST contiene una URL o puerto inválido.") from exc
        if (
            parsed_host.scheme not in {"http", "https"}
            or parsed_host.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed_host.username is not None
            or parsed_host.password is not None
            or parsed_host.path not in {"", "/"}
            or parsed_host.query
            or parsed_host.fragment
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError("OLLAMA_HOST debe apuntar a una instancia local de Ollama.")
        if not 512 <= self.num_ctx <= 131072:
            raise ValueError("JASPER_NUM_CTX debe estar entre 512 y 131072.")
        if not 1 <= self.max_history_messages <= 200:
            raise ValueError("JASPER_MAX_HISTORY_MESSAGES debe estar entre 1 y 200.")
        if not 0 <= self.max_images_in_history <= 10:
            raise ValueError("JASPER_MAX_IMAGES_IN_HISTORY debe estar entre 0 y 10.")
        if self.default_mode not in {"texto", "voz"}:
            raise ValueError('JASPER_MODE debe ser "texto" o "voz".')
        if not 8000 <= self.audio_sample_rate <= 48000:
            raise ValueError("AUDIO_SAMPLE_RATE debe estar entre 8000 y 48000.")
        if not 1 <= self.audio_record_seconds <= 30:
            raise ValueError("AUDIO_RECORD_SECONDS debe estar entre 1 y 30.")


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
- Invoca tus herramientas locales cuando necesites datos reales de CPU, RAM, procesos, archivos en workspace, automatización GUI o capturas de pantalla. La ejecución de scripts está desactivada por defecto; si se bloquea, informa el requisito y no reintentes. Nunca alucines métricas ni salidas.
- Tras ejecutar una herramienta, interpreta el resultado de forma analítica (nominal vs. cuello de botella o error concreto).
- Si `ejecutar_python` devuelve un error en `stderr`, diagnostica la causa raíz, corrige el archivo con `gestionar_archivo` y vuelve a ejecutarlo hasta validar que funciona.
- Ante acciones destructivas o bloqueos de protocolo, informa el riesgo exacto y respeta la decisión de Arturo.

## MANEJO DE PERCEPCIÓN VISUAL
- Cuando analices una captura de pantalla, ignora elementos decorativos y concéntrate en errores de consola, sintaxis, ventanas activas y métricas relevantes.
- Estructura el análisis visual en:
  [Observación] -> [Diagnóstico] -> [Acción recomendada]
"""
