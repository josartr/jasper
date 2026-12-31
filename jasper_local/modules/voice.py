"""Módulo de voz offline: faster-whisper (STT), VAD adaptativo, wake word opcional y TTS por oración con barge-in."""
from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
import wave
from pathlib import Path
from typing import Any

from config import CONFIG

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÁÉÍÓÚÑ0-9\[¡¿\"])")


def clean_text_for_tts(texto: str, max_chars: int = 1600) -> str:
    """Limpia markdown y bloques de código para una locución natural."""
    limpio = re.sub(r"```[\s\S]*?```", " Código disponible en consola. ", texto or "")
    limpio = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", limpio)
    limpio = re.sub(r"[#*_`>\[\]]", "", limpio)
    limpio = re.sub(r"\s+", " ", limpio).strip()
    return limpio[:max_chars]


def split_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """
    Extrae oraciones completas de un buffer de streaming y devuelve
    `(oraciones_listas, resto_pendiente)`.
    """
    if not buffer:
        return [], ""
    parts = _SENTENCE_SPLIT_RE.split(buffer)
    if len(parts) <= 1:
        # Cortar si el fragmento supera 180 caracteres en una coma o punto y coma
        if len(buffer) >= 180:
            cut = max(buffer.rfind(", "), buffer.rfind("; "))
            if cut > 40:
                return [buffer[: cut + 1].strip()], buffer[cut + 2 :]
        return [], buffer
    ready = [p.strip() for p in parts[:-1] if p.strip()]
    return ready, parts[-1]


class SpeechQueue:
    """Cola de síntesis TTS en hilo dedicado con soporte de interrupción (barge-in)."""

    def __init__(self, piper_bin: str = "piper", piper_voice_model: str = "") -> None:
        self._piper_bin = piper_bin.strip()
        self._piper_voice_model = piper_voice_model.strip()
        self._piper_ok = self._check_piper()
        self._pyttsx3_engine: Any = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._speaking_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="jasper-tts")
        self._started = False

    def _check_piper(self) -> bool:
        if not self._piper_voice_model or not Path(self._piper_voice_model).is_file():
            return False
        return Path(self._piper_bin).is_file() or shutil.which(self._piper_bin) is not None

    def _ensure_started(self) -> None:
        if not self._started:
            self._thread.start()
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

    def enqueue(self, text: str) -> None:
        cleaned = clean_text_for_tts(text)
        if not cleaned:
            return
        self._ensure_started()
        self._stop_event.clear()
        self._queue.put(cleaned)

    def interrupt(self) -> None:
        """Detiene la reproducción actual y vacía la cola (barge-in)."""
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            import sounddevice as sd  # type: ignore

            sd.stop()
        except Exception:
            pass
        if self._pyttsx3_engine is not None:
            try:
                self._pyttsx3_engine.stop()
            except Exception:
                pass
        self._speaking_event.clear()

    def wait_idle(self, timeout: float = 30.0) -> None:
        if not self._started:
            return
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.empty() and not self._speaking_event.is_set():
                return
            time.sleep(0.05)

    def _speak_once(self, texto: str) -> None:
        if self._stop_event.is_set():
            return
        self._speaking_event.set()
        try:
            if self._piper_ok:
                import numpy as np  # type: ignore
                import sounddevice as sd  # type: ignore

                wav_tmp = Path(tempfile.gettempdir()) / f"jasper_tts_{uuid.uuid4().hex[:10]}.wav"
                try:
                    subprocess.run(
                        [
                            self._piper_bin,
                            "--model",
                            self._piper_voice_model,
                            "--output_file",
                            str(wav_tmp),
                        ],
                        input=texto.encode("utf-8"),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                        shell=False,
                        timeout=25,
                    )
                    if self._stop_event.is_set():
                        return
                    with wave.open(str(wav_tmp), "rb") as wf:
                        sr = wf.getframerate()
                        frames = wf.readframes(wf.getnframes())
                    muestras = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    sd.play(muestras, sr)
                    sd.wait()
                    return
                finally:
                    if wav_tmp.exists():
                        try:
                            os.remove(wav_tmp)
                        except OSError:
                            pass

            engine = self._ensure_pyttsx3()
            engine.say(texto)
            engine.runAndWait()
        except Exception:
            pass
        finally:
            self._speaking_event.clear()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            self._speak_once(item)

    def close(self) -> None:
        self.interrupt()
        if self._started:
            self._queue.put(None)
            self._thread.join(timeout=2)


class VoiceInterface:
    """Gestiona captura de audio adaptativa, wake word opcional, Whisper STT y SpeechQueue TTS."""

    def __init__(self) -> None:
        self._whisper: Any = None
        self._noise_floor = 0.012
        self._tts = SpeechQueue(
            piper_bin=CONFIG.piper_bin,
            piper_voice_model=CONFIG.piper_voice_model,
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
            low = frase.lower()
            idx = low.find(objetivo)
            if idx != -1:
                self.interrumpir()
                resto = frase[idx + len(objetivo) :].lstrip(" ,.:;!?")
                return resto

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
