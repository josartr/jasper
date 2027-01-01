"""Módulo de voz offline: faster-whisper (STT), VAD adaptativo, wake word fonético, DSP estilo JARVIS, earcons y presencia."""
from __future__ import annotations

import argparse
import importlib.util
import io
import logging
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CONFIG

logger = logging.getLogger("jasper.voice")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÁÉÍÓÚÑ0-9\[¡¿\"])")
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DEFAULT_WAKE_VARIANTS = ("jasper", "yasper", "hasper", "jaspers", "yaspers")

_SPANISH_PHONETIC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bWi-?Fi\b", re.IGNORECASE), "uai fai"),
    (re.compile(r"\bGitHub\b", re.IGNORECASE), "Guit Hab"),
    (re.compile(r"\bPython\b", re.IGNORECASE), "Páiton"),
    (re.compile(r"\bDocker\b", re.IGNORECASE), "Dóker"),
    (re.compile(r"\bGit\b", re.IGNORECASE), "Guit"),
    (re.compile(r"\blocalhost\b", re.IGNORECASE), "lócal jost"),
    (re.compile(r"\bJSON\b", re.IGNORECASE), "yeison"),
    (re.compile(r"\bCPU\b", re.IGNORECASE), "ce pe u"),
    (re.compile(r"\bGPU\b", re.IGNORECASE), "ge pe u"),
    (re.compile(r"\bSSD\b", re.IGNORECASE), "ese ese de"),
    (re.compile(r"\bSSH\b", re.IGNORECASE), "ese ese hache"),
    (re.compile(r"\bURL\b", re.IGNORECASE), "u erre ele"),
    (re.compile(r"\bSQL\b", re.IGNORECASE), "ese cu ele"),
    (re.compile(r"\bAPI\b", re.IGNORECASE), "api"),
    (re.compile(r"\bOK\b", re.IGNORECASE), "okey"),
)


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def clean_text_for_tts(texto: str, max_chars: int = 1600) -> str:
    """Limpia markdown, emojis y normaliza unidades/siglas y fonética técnica para locución natural en español."""
    limpio = re.sub(r"```[\s\S]*?```", " Código disponible en consola. ", texto or "")
    limpio = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", limpio)
    limpio = _EMOJI_RE.sub("", limpio)
    limpio = re.sub(r"\n\s*[-*•]\s+", ". ", limpio)
    limpio = re.sub(r"\bJ\.A\.S\.P\.E\.R\.?", "Jasper", limpio)
    limpio = re.sub(r"(\d+(?:[.,]\d+)?)\s*°\s*C\b", r"\1 grados", limpio)
    limpio = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 por ciento", limpio)
    limpio = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*GB\b", r"\1 gigabytes", limpio)
    limpio = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*MB\b", r"\1 megabytes", limpio)
    limpio = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*ms\b", r"\1 milisegundos", limpio)
    limpio = re.sub(r"[#*_`>\[\]]", "", limpio)
    for pattern, repl in _SPANISH_PHONETIC_RULES:
        limpio = pattern.sub(repl, limpio)
    limpio = re.sub(r"\s+", " ", limpio).strip()
    return limpio[:max_chars]


def parse_voice_blend(spec: str) -> list[tuple[str, float]]:
    """
    Parsea una especificación de voz o mezcla (voice blending) para Kokoro-82M.
    Soporta:
      - `"em_alex"` -> `[("em_alex", 1.0)]`
      - `"em_alex:0.72,bm_george:0.28"` -> pesos normalizados a suma 1.0
      - `"em_alex+em_santa"` -> pesos iguales `[("em_alex", 0.5), ("em_santa", 0.5)]`
    """
    raw = (spec or "").strip()
    if not raw:
        return []
    tokens = [t.strip() for t in re.split(r"[,+]", raw) if t.strip()]
    weighted: list[tuple[str, float]] = []
    all_names: list[str] = []
    for tok in tokens:
        if ":" in tok:
            name_part, weight_part = tok.split(":", 1)
            name = name_part.strip()
            if not name:
                continue
            all_names.append(name)
            try:
                weight = float(weight_part.strip())
            except ValueError:
                continue
            if math.isfinite(weight) and weight > 0.0:
                weighted.append((name, weight))
        else:
            all_names.append(tok)
            weighted.append((tok, 1.0))

    if not all_names:
        return []
    if not weighted:
        eq = 1.0 / float(len(all_names))
        return [(name, eq) for name in all_names]

    total = sum(w for _, w in weighted)
    if total <= 0.0:
        eq = 1.0 / float(len(all_names))
        return [(name, eq) for name in all_names]
    return [(name, w / total) for name, w in weighted]


def split_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """
    Extrae oraciones completas de un buffer de streaming y devuelve
    `(oraciones_listas, resto_pendiente)`.
    """
    if not buffer:
        return [], ""
    parts = _SENTENCE_SPLIT_RE.split(buffer)
    if len(parts) <= 1:
        if len(buffer) >= 180:
            cut = max(buffer.rfind(", "), buffer.rfind("; "))
            if cut > 40:
                return [buffer[: cut + 1].strip()], buffer[cut + 2 :]
        return [], buffer
    ready = [p.strip() for p in parts[:-1] if p.strip()]
    return ready, parts[-1]


def process_jarvis_audio(
    samples: Any,
    sample_rate: int,
    profile: str = "natural",
) -> Any:
    """
    Cadena de postprocesado DSP cálida de estudio (compatible con numpy.ndarray o list[float]):
      - `natural`: HP ~35 Hz + LP suave ~7.8 kHz (de-harshing) + nivelación RMS + fades suaves.
      - `crisp`: HP ~65 Hz + claridad ligera + nivelación RMS + limitador tanh suave.
      - `jarvis`: HP ~60 Hz + claridad muy ligera + LP ~8.5 kHz + aire sutil (11 ms, 0.025) + RMS + tanh.
    """
    prof = (profile or "natural").strip().lower()
    if prof not in {"jarvis", "natural", "crisp"}:
        prof = "natural"

    is_list = isinstance(samples, (list, tuple))
    data = [float(x) for x in samples]
    n = len(data)
    if n == 0 or sample_rate <= 0:
        return samples

    # 1) High-pass 1er orden suave para eliminar DC/rumble preservando calidez vocal
    if prof == "natural":
        cutoff_hp = 35.0
    elif prof == "crisp":
        cutoff_hp = 65.0
    else:
        cutoff_hp = 60.0
    dt = 1.0 / float(sample_rate)
    rc_hp = 1.0 / (2.0 * math.pi * cutoff_hp)
    alpha_hp = rc_hp / (rc_hp + dt)
    hp = [0.0] * n
    prev_x = data[0]
    prev_y = 0.0
    hp[0] = 0.0
    for i in range(1, n):
        x = data[i]
        y = alpha_hp * (prev_y + x - prev_x)
        hp[i] = y
        prev_x = x
        prev_y = y

    out = hp

    # 2) Realce ligero de claridad vocal (sin sonar áspero ni metálico)
    if prof in {"crisp", "jarvis"}:
        boost = 0.07 if prof == "crisp" else 0.05
        emph = [0.0] * n
        emph[0] = out[0]
        for i in range(1, n):
            emph[i] = out[i] + boost * (out[i] - out[i - 1])
        out = emph

    # 3) Low-pass 1er orden suave para atenuar sibilancia/grano int8 en agudos altos
    cutoff_lp = 7800.0 if prof == "natural" else (8500.0 if prof == "jarvis" else 0.0)
    if cutoff_lp > 0.0 and cutoff_lp < (sample_rate * 0.45):
        rc_lp = 1.0 / (2.0 * math.pi * cutoff_lp)
        alpha_lp = dt / (rc_lp + dt)
        lp = [0.0] * n
        lp[0] = out[0]
        prev_lp = out[0]
        for i in range(1, n):
            prev_lp = prev_lp + alpha_lp * (out[i] - prev_lp)
            lp[i] = prev_lp
        out = lp

    # 4) Aire de estudio muy sutil (11 ms, wet 0.025) para el perfil jarvis
    if prof == "jarvis":
        delay_samples = max(1, int(sample_rate * 0.011))
        wet = 0.025
        rev = list(out)
        for i in range(delay_samples, n):
            rev[i] = out[i] + wet * out[i - delay_samples]
        out = rev

    # 5) Nivelación RMS suave + techo de pico seguro / compresión tanh muy leve
    target_rms = 0.14
    peak_ceiling = 0.90 if prof == "natural" else 0.92
    fade_in_n = min(n // 2, max(1, int(sample_rate * 0.010)))
    fade_out_n = min(n - fade_in_n, max(1, int(sample_rate * 0.014)))

    if not is_list:
        try:
            import numpy as np  # type: ignore

            arr = np.asarray(out, dtype=np.float32)
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            if peak > 1e-6:
                rms = float(np.sqrt(np.mean(np.square(arr))))
                rms_gain = min(2.0, target_rms / rms) if rms > 1e-6 else 1.0
                scale = min(rms_gain, peak_ceiling / peak)
                if prof == "natural":
                    arr = np.clip(arr * scale, -peak_ceiling, peak_ceiling)
                else:
                    drive = 1.06 if prof == "jarvis" else 1.10
                    arr = np.tanh(arr * scale * drive) / math.tanh(drive) * peak_ceiling
                    arr = np.clip(arr, -0.95, 0.95)
            if fade_in_n > 0:
                arr[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
            if fade_out_n > 0:
                arr[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)
            return arr.astype(np.float32, copy=False)
        except ImportError:
            pass

    peak = max((abs(x) for x in out), default=0.0)
    if peak > 1e-6:
        rms = math.sqrt(sum(x * x for x in out) / float(n))
        rms_gain = min(2.0, target_rms / rms) if rms > 1e-6 else 1.0
        scale = min(rms_gain, peak_ceiling / peak)
        if prof == "natural":
            out = [max(-peak_ceiling, min(peak_ceiling, x * scale)) for x in out]
        else:
            drive = 1.06 if prof == "jarvis" else 1.10
            norm_tanh = math.tanh(drive)
            out = [
                max(-0.95, min(0.95, math.tanh(x * scale * drive) / norm_tanh * peak_ceiling))
                for x in out
            ]

    # 6) Fade-in (10 ms) / fade-out (14 ms) suave para eliminar cortes bruscos
    for i in range(fade_in_n):
        out[i] *= i / float(fade_in_n)
    for i in range(fade_out_n):
        out[n - 1 - i] *= i / float(fade_out_n)

    if is_list:
        return out
    return out


def synthesize_earcon(kind: str, sample_rate: int = 22050) -> list[float]:
    """Sintetiza tonos breves con envolvente ADSR suave (sin archivos WAV externos)."""
    spec_map: dict[str, list[tuple[float, float, float]]] = {
        "startup": [(520.0, 0.075, 0.22), (780.0, 0.095, 0.24)],
        "wake": [(660.0, 0.045, 0.20), (880.0, 0.055, 0.22)],
        "alert": [(580.0, 0.070, 0.24), (0.0, 0.035, 0.0), (580.0, 0.080, 0.24)],
        "confirm": [(440.0, 0.085, 0.22), (370.0, 0.095, 0.22)],
    }
    notes = spec_map.get((kind or "wake").strip().lower(), spec_map["wake"])
    samples: list[float] = []
    for freq, dur, amp in notes:
        count = max(1, int(sample_rate * dur))
        if freq <= 0.0 or amp <= 0.0:
            samples.extend([0.0] * count)
            continue
        attack = max(1, int(count * 0.14))
        release = max(1, int(count * 0.28))
        for i in range(count):
            t = i / float(sample_rate)
            env = 1.0
            if i < attack:
                env = i / float(attack)
            elif i >= count - release:
                env = (count - 1 - i) / float(max(1, release))
            samples.append(amp * env * math.sin(2.0 * math.pi * freq * t))
    return samples


def match_wake_word(transcript: str, wake_word: str = "jasper") -> tuple[bool, str]:
    """Detecta la palabra de activación tolerando variaciones fonéticas de Whisper en español."""
    raw = (transcript or "").strip()
    if not raw:
        return False, ""
    norm = _strip_accents(raw).lower()
    target = _strip_accents(wake_word or "jasper").lower().strip()
    candidates = list(_DEFAULT_WAKE_VARIANTS) if target == "jasper" else [target]
    if target not in candidates:
        candidates.insert(0, target)

    for cand in candidates:
        m = re.search(rf"\b{re.escape(cand)}\b", norm)
        if m:
            resto = raw[m.end() :].lstrip(" ,.:;!?-—")
            return True, resto
    return False, ""


def is_quiet_hours(quiet_spec: str, now: datetime | None = None) -> bool:
    """Evalúa si la hora local actual cae dentro del rango silencioso `HH-HH` (ej. `23-07`)."""
    spec = (quiet_spec or "").strip()
    if not spec or "-" not in spec:
        return False
    parts = spec.split("-", 1)
    try:
        start_h = int(parts[0].strip())
        end_h = int(parts[1].strip())
    except ValueError:
        return False
    if not (0 <= start_h <= 23 and 0 <= end_h <= 23):
        return False
    local_dt = now.astimezone() if (now is not None and now.tzinfo is not None) else (
        now.replace(tzinfo=timezone.utc).astimezone() if now is not None else datetime.now().astimezone()
    )
    h = local_dt.hour
    if start_h == end_h:
        return False
    if start_h < end_h:
        return start_h <= h < end_h
    return h >= start_h or h < end_h


def build_presence_greeting(
    memory: Any,
    now: datetime | None = None,
    user_name: str = "Arturo",
) -> str:
    """Genera un saludo contextual breve y funcional basado en la hora y el estado real en SQLite."""
    local_dt = now.astimezone() if (now is not None and now.tzinfo is not None) else (
        now.replace(tzinfo=timezone.utc).astimezone() if now is not None else datetime.now().astimezone()
    )
    hour = local_dt.hour
    if 5 <= hour < 12:
        saludo = "Buenos días"
    elif 12 <= hour < 20:
        saludo = "Buenas tardes"
    else:
        saludo = "Buenas noches"

    notes: list[str] = []
    if memory is not None:
        try:
            day_start = local_dt.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
            day_end = local_dt.replace(hour=23, minute=59, second=59, microsecond=0).astimezone(timezone.utc)
            ev_count = len(memory.listar_eventos(start_iso=day_start.isoformat(), end_iso=day_end.isoformat()))
            if ev_count:
                notes.append(f"{ev_count} evento{'s' if ev_count != 1 else ''} hoy")
        except Exception:
            pass
        try:
            high_tasks = len(memory.listar_tareas(status="pending", priority="alta", limite=20))
            if high_tasks:
                notes.append(
                    f"{high_tasks} tarea{'s' if high_tasks != 1 else ''} prioritaria{'s' if high_tasks != 1 else ''} pendiente{'s' if high_tasks != 1 else ''}"
                )
        except Exception:
            pass
        try:
            alert_count = len(memory.listar_alertas(only_unacked=True, limite=10))
            if alert_count:
                notes.append(f"{alert_count} alerta{'s' if alert_count != 1 else ''} activa{'s' if alert_count != 1 else ''}")
        except Exception:
            pass

    if notes:
        return f"En línea. {saludo}, {user_name}. {', '.join(notes)}."
    return f"En línea. {saludo}, {user_name}. Sistemas nominales."


def _samples_to_wav_bytes(samples: Any, sample_rate: int) -> bytes:
    """Convierte muestras float [-1.0, 1.0] (list o ndarray) a WAV PCM 16-bit mono en memoria."""
    pcm_vals = [max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in samples]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(struct.pack(f"<{len(pcm_vals)}h", *pcm_vals))
    return buf.getvalue()


def _play_audio_blocking(samples: Any, sample_rate: int) -> None:
    """Reproduce audio con sounddevice; en Windows hace fallback a winsound si PortAudio falla."""
    try:
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        arr = np.asarray(samples, dtype=np.float32)
        sd.play(arr, sample_rate)
        sd.wait()
        return
    except Exception as exc:
        logger.warning("sounddevice falló (%s); intentando reproducción nativa.", exc)
        if sys.platform == "win32":
            import winsound  # type: ignore

            winsound.PlaySound(_samples_to_wav_bytes(samples, sample_rate), winsound.SND_MEMORY)
            return
        raise


class SpeechQueue:
    """Cola de síntesis TTS en pipeline de 2 etapas (pre-síntesis + reproducción sin cortes) con Kokoro-82M / Piper / pyttsx3."""

    def __init__(
        self,
        piper_bin: str = "piper",
        piper_voice_model: str = "",
        postprocess: bool = True,
        voice_profile: str = "natural",
        earcons: bool = True,
        piper_length_scale: float = 1.06,
        piper_noise_scale: float = 0.55,
        piper_noise_w: float = 0.75,
        piper_sentence_silence: float = 0.28,
        piper_speaker: str = "",
        kokoro_model_path: str = "",
        kokoro_voices_path: str = "",
        kokoro_voice: str = "em_alex",
        kokoro_lang: str = "es",
        kokoro_speed: float = 1.0,
    ) -> None:
        self._piper_bin = piper_bin.strip()
        self._piper_voice_model = piper_voice_model.strip()
        self._piper_length_scale = float(piper_length_scale)
        self._piper_noise_scale = float(piper_noise_scale)
        self._piper_noise_w = float(piper_noise_w)
        self._piper_sentence_silence = float(piper_sentence_silence)
        self._piper_speaker = str(piper_speaker or "").strip()
        self._kokoro_model_path = str(kokoro_model_path or "").strip()
        self._kokoro_voices_path = str(kokoro_voices_path or "").strip()
        self._kokoro_voice = str(kokoro_voice or "em_alex").strip() or "em_alex"
        self._kokoro_lang = str(kokoro_lang or "es").strip() or "es"
        self._kokoro_speed = float(kokoro_speed)
        self._postprocess = bool(postprocess)
        self._voice_profile = (voice_profile or "natural").strip().lower()
        self._earcons = bool(earcons)
        self._kokoro_ok = self._check_kokoro()
        self._kokoro_engine: Any = None
        self._kokoro_voice_cache: dict[str, Any] = {}
        self._piper_ok = self._check_piper()
        self._pyttsx3_engine: Any = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._play_queue: queue.Queue[tuple[str, Any, int] | None] = queue.Queue(maxsize=3)
        self._stop_event = threading.Event()
        self._speaking_event = threading.Event()
        self._state_lock = threading.Lock()
        self._pending_items = 0
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="jasper-tts-synth")
        self._play_thread = threading.Thread(target=self._play_worker, daemon=True, name="jasper-tts-play")
        self._started = False

    def _decrement_pending(self, count: int = 1) -> None:
        with self._state_lock:
            self._pending_items = max(0, self._pending_items - count)
            if self._pending_items == 0 and not self._speaking_event.is_set():
                self._idle_event.set()

    def _check_kokoro(self) -> bool:
        if not self._kokoro_model_path or not self._kokoro_voices_path:
            return False
        if not Path(self._kokoro_model_path).is_file():
            return False
        if not Path(self._kokoro_voices_path).is_file():
            return False
        return importlib.util.find_spec("kokoro_onnx") is not None

    def _check_piper(self) -> bool:
        if not self._piper_voice_model:
            return False
        if not Path(self._piper_voice_model).is_file():
            return False
        if not Path(f"{self._piper_voice_model}.json").is_file():
            return False
        return Path(self._piper_bin).is_file() or shutil.which(self._piper_bin) is not None

    @property
    def active_engine(self) -> str:
        if self._kokoro_ok:
            return "kokoro"
        if self._piper_ok:
            return "piper"
        return "pyttsx3"

    def _build_piper_cmd(self, output_wav: Path) -> list[str]:
        cmd = [
            self._piper_bin,
            "--model",
            self._piper_voice_model,
            "--output_file",
            str(output_wav),
            "--length_scale",
            f"{self._piper_length_scale:.2f}",
            "--noise_scale",
            f"{self._piper_noise_scale:.2f}",
            "--noise_w",
            f"{self._piper_noise_w:.2f}",
            "--sentence_silence",
            f"{self._piper_sentence_silence:.2f}",
        ]
        if self._piper_speaker:
            cmd.extend(["--speaker", self._piper_speaker])
        return cmd

    def _ensure_kokoro(self) -> Any:
        if self._kokoro_engine is None:
            from kokoro_onnx import Kokoro  # type: ignore

            self._kokoro_engine = Kokoro(self._kokoro_model_path, self._kokoro_voices_path)
        return self._kokoro_engine

    def _resolve_kokoro_voice(self, kokoro: Any, voice_spec: str) -> Any:
        parts = parse_voice_blend(voice_spec)
        if not parts:
            return voice_spec
        if len(parts) == 1:
            return parts[0][0]
        cache_key = ",".join(f"{name}:{w:.4f}" for name, w in parts)
        if cache_key in self._kokoro_voice_cache:
            return self._kokoro_voice_cache[cache_key]

        blended: Any = None
        for name, weight in parts:
            style = kokoro.get_voice_style(name)
            if blended is None:
                if isinstance(style, (list, tuple)):
                    blended = [float(x) * weight for x in style]
                else:
                    blended = style * weight
            else:
                if isinstance(blended, list):
                    blended = [b + float(x) * weight for b, x in zip(blended, style)]
                else:
                    blended = blended + (style * weight)
        self._kokoro_voice_cache[cache_key] = blended
        return blended

    def _ensure_started(self) -> None:
        if not self._started:
            self._thread.start()
            self._play_thread.start()
            self._started = True

    def _ensure_pyttsx3(self) -> Any:
        if self._pyttsx3_engine is None:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.setProperty("rate", 180)
            for voz in engine.getProperty("voices"):
                nombre = (getattr(voz, "name", "") or "").lower()
                if any(tok in nombre for tok in ("spanish", "español", "helena", "pablo", "jorge")):
                    engine.setProperty("voice", voz.id)
                    break
            self._pyttsx3_engine = engine
        return self._pyttsx3_engine

    @property
    def is_speaking(self) -> bool:
        return self._speaking_event.is_set()

    def play_earcon(self, kind: str) -> None:
        if not self._earcons:
            return
        try:
            _play_audio_blocking(synthesize_earcon(kind, sample_rate=22050), 22050)
        except Exception as exc:
            logger.warning("Error reproduciendo earcon '%s': %s", kind, exc)

    def enqueue(self, text: str) -> None:
        cleaned = clean_text_for_tts(text)
        if not cleaned:
            return
        self._stop_event.clear()
        with self._state_lock:
            self._pending_items += 1
            self._idle_event.clear()
        self._ensure_started()
        self._queue.put(cleaned)

    def interrupt(self) -> None:
        """Detiene la reproducción actual y vacía ambas colas del pipeline (barge-in)."""
        self._stop_event.set()
        drained = 0
        for q in (self._queue, self._play_queue):
            while True:
                try:
                    item = q.get_nowait()
                    if item is not None:
                        drained += 1
                except queue.Empty:
                    break
        self._decrement_pending(drained)
        try:
            import sounddevice as sd  # type: ignore

            sd.stop()
        except Exception:
            pass
        if sys.platform == "win32":
            try:
                import winsound  # type: ignore

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if self._pyttsx3_engine is not None:
            try:
                self._pyttsx3_engine.stop()
            except Exception:
                pass
        self._speaking_event.clear()

    def wait_idle(self, timeout: float = 30.0) -> None:
        self._idle_event.wait(timeout=timeout)

    def _synthesize_audio(self, texto: str) -> tuple[Any, int] | None:
        """Sintetiza PCM + DSP vía Kokoro-82M o Piper; devuelve None para fallback a pyttsx3."""
        if self._kokoro_ok:
            try:
                kokoro = self._ensure_kokoro()
                resolved_voice = self._resolve_kokoro_voice(kokoro, self._kokoro_voice)
                muestras, sr = kokoro.create(
                    texto,
                    voice=resolved_voice,
                    speed=self._kokoro_speed,
                    lang=self._kokoro_lang,
                )
                if self._postprocess:
                    muestras = process_jarvis_audio(muestras, int(sr), profile=self._voice_profile)
                return muestras, int(sr)
            except Exception as exc:
                logger.warning("Error en Kokoro TTS (%s); usando fallback.", exc)

        if self._piper_ok:
            wav_tmp = Path(tempfile.gettempdir()) / f"jasper_tts_{uuid.uuid4().hex[:10]}.wav"
            try:
                piper_path = Path(self._piper_bin)
                piper_cwd = str(piper_path.resolve().parent) if piper_path.is_file() else None
                proc = subprocess.run(
                    self._build_piper_cmd(wav_tmp),
                    input=texto.encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    cwd=piper_cwd,
                    check=False,
                    shell=False,
                    timeout=25,
                )
                if proc.returncode != 0:
                    err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(err_msg or f"exit {proc.returncode}")
                if not wav_tmp.is_file() or wav_tmp.stat().st_size <= 44:
                    raise RuntimeError("Piper generó un archivo WAV vacío o inválido.")
                with wave.open(str(wav_tmp), "rb") as wf:
                    sr = wf.getframerate()
                    nframes = wf.getnframes()
                    frames = wf.readframes(nframes)
                try:
                    import numpy as np  # type: ignore

                    muestras_piper: Any = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                except ImportError:
                    count = len(frames) // 2
                    muestras_piper = [val / 32768.0 for val in struct.unpack(f"<{count}h", frames[: count * 2])]
                if self._postprocess:
                    muestras_piper = process_jarvis_audio(muestras_piper, sr, profile=self._voice_profile)
                return muestras_piper, int(sr)
            except Exception as exc:
                logger.warning("Error en Piper TTS (%s); usando fallback pyttsx3.", exc)
            finally:
                if wav_tmp.exists():
                    try:
                        os.remove(wav_tmp)
                    except OSError:
                        pass

        return None

    def _play_item(self, item: tuple[str, Any, int]) -> None:
        kind, payload, sr = item
        if kind == "pcm":
            _play_audio_blocking(payload, sr)
        else:
            engine = self._ensure_pyttsx3()
            engine.say(payload)
            engine.runAndWait()

    def _speak_once(self, texto: str) -> None:
        if self._stop_event.is_set():
            return
        self._speaking_event.set()
        try:
            synthesized = self._synthesize_audio(texto)
            if self._stop_event.is_set():
                return
            item: tuple[str, Any, int] = (
                ("pcm", synthesized[0], synthesized[1])
                if synthesized is not None
                else ("pyttsx3", texto, 0)
            )
            self._play_item(item)
        except Exception as exc:
            logger.warning("Error en síntesis TTS: %s", exc)
        finally:
            self._speaking_event.clear()

    def _worker(self) -> None:
        while True:
            texto = self._queue.get()
            if texto is None:
                return
            if self._stop_event.is_set():
                self._decrement_pending()
                continue
            try:
                synthesized = self._synthesize_audio(texto)
            except Exception as exc:
                logger.warning("Error sintetizando audio TTS: %s", exc)
                synthesized = None
            if self._stop_event.is_set():
                self._decrement_pending()
                continue
            item: tuple[str, Any, int] = (
                ("pcm", synthesized[0], int(synthesized[1]))
                if synthesized is not None
                else ("pyttsx3", texto, 0)
            )
            while True:
                if self._stop_event.is_set():
                    self._decrement_pending()
                    break
                try:
                    self._play_queue.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def _play_worker(self) -> None:
        while True:
            item = self._play_queue.get()
            if item is None:
                return
            try:
                if not self._stop_event.is_set():
                    self._speaking_event.set()
                    try:
                        self._play_item(item)
                        if not self._stop_event.is_set() and not self._play_queue.empty():
                            time.sleep(0.12)
                    except Exception as exc:
                        logger.warning("Error en reproducción TTS: %s", exc)
                    finally:
                        self._speaking_event.clear()
            finally:
                self._decrement_pending()

    def close(self) -> None:
        self.interrupt()
        if self._started:
            self._queue.put(None)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                try:
                    self._play_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue
            self._thread.join(timeout=2)
            self._play_thread.join(timeout=2)


class VoiceInterface:
    """Gestiona captura de audio adaptativa, wake word fonético, Whisper STT y SpeechQueue TTS con DSP."""

    def __init__(self) -> None:
        self._whisper: Any = None
        self._noise_floor = 0.012
        self._tts = SpeechQueue(
            piper_bin=CONFIG.piper_bin,
            piper_voice_model=CONFIG.piper_voice_model,
            postprocess=CONFIG.voice_postprocess,
            voice_profile=CONFIG.voice_profile,
            earcons=CONFIG.voice_earcons,
            piper_length_scale=CONFIG.piper_length_scale,
            piper_noise_scale=CONFIG.piper_noise_scale,
            piper_noise_w=CONFIG.piper_noise_w,
            piper_sentence_silence=CONFIG.piper_sentence_silence,
            piper_speaker=CONFIG.piper_speaker,
            kokoro_model_path=CONFIG.kokoro_model_path,
            kokoro_voices_path=CONFIG.kokoro_voices_path,
            kokoro_voice=CONFIG.kokoro_voice,
            kokoro_lang=CONFIG.kokoro_lang,
            kokoro_speed=CONFIG.kokoro_speed,
        )

    def _ensure_whisper(self) -> Any:
        if self._whisper is None:
            from faster_whisper import WhisperModel  # type: ignore

            print(
                f"  [Voz :: Cargando faster-whisper ({CONFIG.whisper_model}, "
                f"{CONFIG.whisper_compute_type})...]"
            )
            self._whisper = WhisperModel(
                CONFIG.whisper_model,
                device=CONFIG.whisper_device,
                compute_type=CONFIG.whisper_compute_type,
            )
        return self._whisper

    def calibrar_ruido(self, duracion_seg: float = 0.8) -> float:
        """Mide el ruido ambiente para ajustar dinámicamente el umbral de voz."""
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        sr = CONFIG.audio_sample_rate
        muestras = int(sr * duracion_seg)
        audio = sd.rec(muestras, samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        rms = float(np.sqrt(np.mean(np.square(audio))))
        self._noise_floor = max(0.008, min(0.08, rms * 2.4))
        return self._noise_floor

    def escuchar(
        self,
        duracion_max_seg: int | None = None,
        umbral_silencio: float | None = None,
        silencio_fin_seg: float = 1.2,
    ) -> str:
        """Graba audio con detección de silencio adaptativa y transcribe en local."""
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        sr = CONFIG.audio_sample_rate
        max_seg = duracion_max_seg or CONFIG.audio_record_seconds
        umbral = umbral_silencio if umbral_silencio is not None else self._noise_floor
        bloque_seg = 0.15
        bloque_muestras = int(sr * bloque_seg)

        print(f"  [Escuchando hasta {max_seg}s (umbral={umbral:.3f})... habla ahora]")
        fragmentos: list[Any] = []
        hablo_algo = False
        bloques_silencio = 0
        bloques_para_cortar = max(2, int(silencio_fin_seg / bloque_seg))
        total_bloques = max(5, int(max_seg / bloque_seg))

        with sd.InputStream(samplerate=sr, channels=1, dtype="float32") as stream:
            for _ in range(total_bloques):
                datos, _ = stream.read(bloque_muestras)
                rms = float(np.sqrt(np.mean(np.square(datos))))
                fragmentos.append(datos.copy())
                if rms >= umbral:
                    if not hablo_algo and CONFIG.voice_barge_in and self._tts.is_speaking:
                        self._tts.interrupt()
                    hablo_algo = True
                    bloques_silencio = 0
                elif hablo_algo:
                    bloques_silencio += 1
                    if bloques_silencio >= bloques_para_cortar:
                        break

        if not fragmentos or not hablo_algo:
            return ""

        audio = np.concatenate(fragmentos, axis=0).flatten()
        whisper = self._ensure_whisper()
        segmentos, _ = whisper.transcribe(
            audio,
            language="es",
            beam_size=1,
            vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segmentos).strip()

    def esperar_activacion(self, wake_word: str | None = None) -> str | None:
        """
        Escucha en bucle ligero hasta detectar la palabra de activación (por defecto 'jasper').
        Devuelve el texto restante de la orden si se dijo en la misma frase, o '' si solo llamó.
        """
        objetivo = (wake_word or CONFIG.voice_wake_word).lower().strip()
        try:
            self.calibrar_ruido(0.6)
        except Exception:
            pass
        while True:
            frase = self.escuchar(duracion_max_seg=5, silencio_fin_seg=0.9)
            if not frase:
                continue
            matched, resto = match_wake_word(frase, objetivo)
            if matched:
                self.interrumpir()
                self.play_earcon("wake")
                return resto

    def play_earcon(self, kind: str) -> None:
        self._tts.play_earcon(kind)

    def hablar(self, texto: str, blocking: bool = True) -> None:
        self._tts.enqueue(texto)
        if blocking:
            self._tts.wait_idle()

    def hablar_oracion(self, oracion: str) -> None:
        self._tts.enqueue(oracion)

    def interrumpir(self) -> None:
        self._tts.interrupt()

    def cerrar(self) -> None:
        self._tts.close()


_DEFAULT_AUDITION_TEXT = (
    "Sistemas nominales, Arturo. Revisé tu correo y tu agenda: todo está en orden. ¿En qué te ayudo?"
)


def run_voice_audition(text: str = _DEFAULT_AUDITION_TEXT) -> None:
    """Reproduce presets curados de voz (Kokoro-82M blends o Piper) e imprime las líneas exactas para .env."""
    logging.basicConfig(level=logging.WARNING)
    sample_text = (text or _DEFAULT_AUDITION_TEXT).strip()
    kokoro_ready = (
        bool(CONFIG.kokoro_model_path)
        and bool(CONFIG.kokoro_voices_path)
        and Path(CONFIG.kokoro_model_path).is_file()
        and Path(CONFIG.kokoro_voices_path).is_file()
        and importlib.util.find_spec("kokoro_onnx") is not None
    )

    if kokoro_ready:
        presets: list[tuple[str, dict[str, Any]]] = [
            (
                "1) Español masculino limpio",
                {"voice": "em_alex", "speed": 0.98, "profile": "natural"},
            ),
            (
                "2) Español + timbre cálido británico estilo J.A.R.V.I.S.",
                {"voice": "em_alex:0.72,bm_george:0.28", "speed": 0.97, "profile": "natural"},
            ),
            (
                "3) Español masculino más grave y sereno",
                {"voice": "em_alex:0.75,em_santa:0.25", "speed": 0.98, "profile": "natural"},
            ),
            (
                "4) Mezcla J.A.R.V.I.S. con aire sutil de estudio",
                {"voice": "em_alex:0.72,bm_george:0.28", "speed": 0.97, "profile": "jarvis"},
            ),
        ]
        print(f"Audición de voz con Kokoro-82M ({Path(CONFIG.kokoro_model_path).name})\n")
        for label, cfg in presets:
            print(f"=== {label} ===")
            print(
                f"  KOKORO_VOICE={cfg['voice']}\n"
                f"  KOKORO_SPEED={cfg['speed']}\n"
                f"  JASPER_VOICE_PROFILE={cfg['profile']}"
            )
            sq = SpeechQueue(
                postprocess=True,
                voice_profile=cfg["profile"],
                earcons=False,
                kokoro_model_path=CONFIG.kokoro_model_path,
                kokoro_voices_path=CONFIG.kokoro_voices_path,
                kokoro_voice=cfg["voice"],
                kokoro_lang=CONFIG.kokoro_lang,
                kokoro_speed=cfg["speed"],
            )
            try:
                sq.enqueue(sample_text)
                sq.wait_idle(timeout=45.0)
            finally:
                sq.close()
            time.sleep(0.35)
        print("\nCopia las líneas de tu preset favorito en jasper_local\\.env.")
        return

    piper_ready = (
        bool(CONFIG.piper_voice_model)
        and Path(CONFIG.piper_voice_model).is_file()
        and Path(f"{CONFIG.piper_voice_model}.json").is_file()
        and (Path(CONFIG.piper_bin).is_file() or shutil.which(CONFIG.piper_bin) is not None)
    )
    if piper_ready:
        piper_presets: list[tuple[str, dict[str, Any]]] = [
            (
                "1) Piper natural (cadencia equilibrada)",
                {"profile": "natural", "length": 1.06, "noise": 0.55},
            ),
            (
                "2) Piper natural (más pausado y suave)",
                {"profile": "natural", "length": 1.10, "noise": 0.50},
            ),
            (
                "3) Piper estilo J.A.R.V.I.S. (aire sutil de estudio)",
                {"profile": "jarvis", "length": 1.06, "noise": 0.55},
            ),
        ]
        print(f"Audición de voz con Piper ({Path(CONFIG.piper_voice_model).name})\n")
        for label, cfg in piper_presets:
            print(f"=== {label} ===")
            print(
                f"  JASPER_VOICE_PROFILE={cfg['profile']}\n"
                f"  PIPER_LENGTH_SCALE={cfg['length']}\n"
                f"  PIPER_NOISE_SCALE={cfg['noise']}"
            )
            sq = SpeechQueue(
                piper_bin=CONFIG.piper_bin,
                piper_voice_model=CONFIG.piper_voice_model,
                postprocess=True,
                voice_profile=cfg["profile"],
                earcons=False,
                piper_length_scale=cfg["length"],
                piper_noise_scale=cfg["noise"],
                piper_noise_w=CONFIG.piper_noise_w,
                piper_sentence_silence=CONFIG.piper_sentence_silence,
                piper_speaker=CONFIG.piper_speaker,
            )
            try:
                sq.enqueue(sample_text)
                sq.wait_idle(timeout=45.0)
            finally:
                sq.close()
            time.sleep(0.35)
        print("\nCopia las líneas de tu preset favorito en jasper_local\\.env.")
        return

    print(
        "No se encontró Kokoro-82M ni Piper configurado.\n"
        "Define KOKORO_MODEL_PATH y KOKORO_VOICES_PATH (recomendado) o PIPER_VOICE_MODEL en jasper_local\\.env."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Utilidades del módulo de voz local de J.A.S.P.E.R.")
    parser.add_argument("--probar", action="store_true", help="Reproduce presets de voz para comparar en vivo.")
    parser.add_argument("--texto", type=str, default=_DEFAULT_AUDITION_TEXT, help="Frase de prueba opcional.")
    args = parser.parse_args()
    if args.probar:
        run_voice_audition(args.texto)
    else:
        parser.print_help()
