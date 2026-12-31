"""Módulo de voz bidireccional 100% offline: faster-whisper (STT) + piper/pyttsx3 (TTS)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from config import CONFIG


class VoiceInterface:
    """Gestiona captura de audio local, transcripción int8 y síntesis de voz sin APIs."""

    def __init__(self) -> None:
        print(
            f"  [Voz :: Cargando faster-whisper ({CONFIG.whisper_model}, "
            f"{CONFIG.whisper_compute_type})...]"
        )
        self._whisper = WhisperModel(
            CONFIG.whisper_model,
            device=CONFIG.whisper_device,
            compute_type=CONFIG.whisper_compute_type,
        )

        self._piper_disponible = self._verificar_piper()
        self._pyttsx3_engine = None
        if not self._piper_disponible:
            import pyttsx3

            self._pyttsx3_engine = pyttsx3.init()
            self._pyttsx3_engine.setProperty("rate", 178)
            for voz in self._pyttsx3_engine.getProperty("voices"):
                nombre = (getattr(voz, "name", "") or "").lower()
                if "spanish" in nombre or "español" in nombre or "helena" in nombre or "pablo" in nombre:
                    self._pyttsx3_engine.setProperty("voice", voz.id)
                    break

    def _verificar_piper(self) -> bool:
        modelo = CONFIG.piper_voice_model.strip()
        if not modelo or not Path(modelo).is_file():
            return False
        binario = CONFIG.piper_bin.strip()
        return Path(binario).is_file() or shutil.which(binario) is not None

    def escuchar(
        self,
        duracion_max_seg: int | None = None,
        umbral_silencio: float = 0.012,
        silencio_fin_seg: float = 1.4,
    ) -> str:
        """Graba audio desde el micrófono con detección de silencio y transcribe en local."""
        sr = CONFIG.audio_sample_rate
        max_seg = duracion_max_seg or CONFIG.audio_record_seconds
        bloque_seg = 0.2
        bloque_muestras = int(sr * bloque_seg)

        print(f"  [Escuchando hasta {max_seg}s... habla ahora]")
        fragmentos: list[np.ndarray] = []
        hablo_algo = False
        bloques_silencio = 0
        bloques_para_cortar = max(2, int(silencio_fin_seg / bloque_seg))
        total_bloques = max(5, int(max_seg / bloque_seg))

        with sd.InputStream(samplerate=sr, channels=1, dtype="float32") as stream:
            for _ in range(total_bloques):
                datos, _ = stream.read(bloque_muestras)
                rms = float(np.sqrt(np.mean(np.square(datos))))
                fragmentos.append(datos.copy())
                if rms >= umbral_silencio:
                    hablo_algo = True
                    bloques_silencio = 0
                elif hablo_algo:
                    bloques_silencio += 1
                    if bloques_silencio >= bloques_para_cortar:
                        break

        if not fragmentos or not hablo_algo:
            return ""

        audio = np.concatenate(fragmentos, axis=0).flatten()
        segmentos, _ = self._whisper.transcribe(
            audio,
            language="es",
            beam_size=1,
            vad_filter=True,
        )
        texto = " ".join(seg.text.strip() for seg in segmentos).strip()
        return texto

    def _limpiar_para_voz(self, texto: str) -> str:
        limpio = re.sub(r"```[\s\S]*?```", " Código disponible en consola. ", texto)
        limpio = re.sub(r"[#*_`>\[\]]", "", limpio)
        limpio = re.sub(r"\s+", " ", limpio).strip()
        return limpio[:700]

    def hablar(self, texto: str) -> None:
        """Sintetiza respuesta con Piper TTS si está disponible; fallback automático a pyttsx3."""
        limpio = self._limpiar_para_voz(texto)
        if not limpio:
            return

        if self._piper_disponible:
            wav_tmp = Path(tempfile.gettempdir()) / "jasper_tts_out.wav"
            try:
                subprocess.run(
                    [
                        CONFIG.piper_bin,
                        "--model",
                        CONFIG.piper_voice_model,
                        "--output_file",
                        str(wav_tmp),
                    ],
                    input=limpio.encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                    shell=False,
                    timeout=20,
                )
                with wave.open(str(wav_tmp), "rb") as wf:
                    sr = wf.getframerate()
                    frames = wf.readframes(wf.getnframes())
                    muestras = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    sd.play(muestras, sr)
                    sd.wait()
                return
            except Exception:
                pass
            finally:
                if wav_tmp.exists():
                    try:
                        os.remove(wav_tmp)
                    except OSError:
                        pass

        if self._pyttsx3_engine is not None:
            self._pyttsx3_engine.say(limpio)
            self._pyttsx3_engine.runAndWait()
