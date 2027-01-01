from datetime import datetime, timezone
import io
import math
import tempfile
import time
import unittest
import wave
from pathlib import Path

from core.memory import JasperMemory
from modules.vision import map_normalized_coords
from modules.voice import (
    SpeechQueue,
    _samples_to_wav_bytes,
    build_presence_greeting,
    clean_text_for_tts,
    is_quiet_hours,
    match_wake_word,
    parse_voice_blend,
    process_jarvis_audio,
    split_complete_sentences,
    synthesize_earcon,
)


class VoiceAndVisionTests(unittest.TestCase):
    def test_normalized_coord_mapping(self) -> None:
        self.assertEqual(map_normalized_coords(0, 0, 1920, 1080), (0, 0))
        self.assertEqual(map_normalized_coords(1000, 1000, 1920, 1080), (1919, 1079))
        px, py = map_normalized_coords(500, 500, 1920, 1080)
        self.assertIn(px, (959, 960))
        self.assertIn(py, (539, 540))
        self.assertEqual(map_normalized_coords(-50, 1500, 1280, 720), (0, 719))

    def test_sentence_splitting_and_tts_cleaning(self) -> None:
        ready, rem = split_complete_sentences("Sistemas en línea. CPU nominal. Analizando")
        self.assertEqual(ready, ["Sistemas en línea.", "CPU nominal."])
        self.assertEqual(rem, "Analizando")

        cleaned = clean_text_for_tts("## Título\n```python\nprint(1)\n```\nVer [docs](https://local).")
        self.assertNotIn("print(1)", cleaned)
        self.assertIn("Código disponible en consola", cleaned)
        self.assertIn("Ver docs.", cleaned)

        norm = clean_text_for_tts("J.A.S.P.E.R. reporta 21.5 °C, CPU 45%, 24 GB RAM y 12 ms ✅")
        self.assertIn("Jasper", norm)
        self.assertIn("21.5 grados", norm)
        self.assertIn("45 por ciento", norm)
        self.assertIn("24 gigabytes", norm)
        self.assertIn("12 milisegundos", norm)
        self.assertIn("ce pe u", norm)
        self.assertNotIn("✅", norm)

        phon = clean_text_for_tts("Wi-Fi listo, Python y Docker OK en localhost, GitHub JSON SQL")
        self.assertIn("uai fai", phon)
        self.assertIn("Páiton", phon)
        self.assertIn("Dóker", phon)
        self.assertIn("okey", phon)
        self.assertIn("lócal jost", phon)
        self.assertIn("Guit Hab", phon)
        self.assertIn("yeison", phon)
        self.assertIn("ese cu ele", phon)

    def test_jarvis_dsp_earcons_and_wake_word(self) -> None:
        sr = 22050
        # Señal con offset DC + tono vocal 220 Hz
        raw = [0.25 + 0.5 * math.sin(2.0 * math.pi * 220.0 * i / sr) for i in range(1200)]
        for profile in ("jarvis", "crisp", "natural"):
            out = process_jarvis_audio(raw, sr, profile=profile)
            self.assertEqual(len(out), len(raw))
            self.assertLessEqual(max(abs(x) for x in out), 0.95)
            mean_val = sum(out) / len(out)
            self.assertLess(abs(mean_val), 0.05)  # DC eliminado
            self.assertGreater(max(abs(x) for x in out), 0.1)

        for kind in ("startup", "wake", "alert", "confirm"):
            tone = synthesize_earcon(kind, sample_rate=sr)
            self.assertGreater(len(tone), 500)
            self.assertLessEqual(max(abs(x) for x in tone), 0.5)

        self.assertEqual(match_wake_word("Yasper revisa mis correos", "jasper"), (True, "revisa mis correos"))
        self.assertEqual(match_wake_word("Jasper, estado", "jasper"), (True, "estado"))
        self.assertEqual(match_wake_word("Hola sistema", "jasper"), (False, ""))

    def test_quiet_hours_and_presence_greeting(self) -> None:
        night = datetime(2027, 1, 1, 2, 30, tzinfo=timezone.utc)
        day = datetime(2027, 1, 1, 14, 0, tzinfo=timezone.utc)
        self.assertTrue(is_quiet_hours("23-07", now=night.astimezone()))
        # Forzar evaluación en zona local equivalente
        local_night = datetime.now().astimezone().replace(hour=2, minute=0)
        local_day = datetime.now().astimezone().replace(hour=14, minute=0)
        self.assertTrue(is_quiet_hours("23-07", now=local_night))
        self.assertFalse(is_quiet_hours("23-07", now=local_day))
        self.assertFalse(is_quiet_hours("", now=local_night))

        with tempfile.TemporaryDirectory() as tmp:
            mem = JasperMemory(Path(tmp) / "p.db")
            try:
                g_clean = build_presence_greeting(mem, now=local_day)
                self.assertIn("Buenas tardes, Arturo", g_clean)
                self.assertIn("Sistemas nominales", g_clean)

                mem.crear_evento("Standup", local_day.astimezone(timezone.utc).isoformat())
                mem.crear_tarea("Pagar agua", list_name="hogar", priority="alta")
                mem.registrar_alerta("telemetry", "warning", "RAM alta", "ram")
                g_busy = build_presence_greeting(mem, now=local_day)
                self.assertIn("1 evento hoy", g_busy)
                self.assertIn("1 tarea prioritaria pendiente", g_busy)
                self.assertIn("1 alerta activa", g_busy)
            finally:
                mem.cerrar()

    def test_speech_queue_wait_idle_waits_for_worker_completion(self) -> None:
        sq = SpeechQueue(earcons=False)
        synthesized: list[str] = []
        played: list[str] = []

        def fake_synth(texto: str):
            time.sleep(0.03)
            synthesized.append(texto)
            return ([0.0, 0.1, 0.0], 22050)

        def fake_play(item) -> None:
            time.sleep(0.04)
            played.append(synthesized[len(played)])

        sq._synthesize_audio = fake_synth  # type: ignore[method-assign]
        sq._play_item = fake_play  # type: ignore[method-assign]
        try:
            sq.enqueue("Primera oración.")
            sq.enqueue("Segunda oración.")
            sq.wait_idle(timeout=2.0)
        finally:
            sq.close()
        self.assertEqual(synthesized, ["Primera oración.", "Segunda oración."])
        self.assertEqual(played, ["Primera oración.", "Segunda oración."])

    def test_parse_voice_blend_and_kokoro_blend_resolution(self) -> None:
        self.assertEqual(parse_voice_blend(""), [])
        self.assertEqual(parse_voice_blend("em_alex"), [("em_alex", 1.0)])
        self.assertEqual(
            parse_voice_blend("em_alex+em_santa"),
            [("em_alex", 0.5), ("em_santa", 0.5)],
        )
        weighted = parse_voice_blend("em_alex:0.72,bm_george:0.28")
        self.assertEqual(len(weighted), 2)
        self.assertAlmostEqual(weighted[0][1], 0.72)
        self.assertAlmostEqual(weighted[1][1], 0.28)
        self.assertEqual(parse_voice_blend("em_alex:0.8,bm_george:0"), [("em_alex", 1.0)])
        self.assertEqual(
            parse_voice_blend("em_alex:0,bm_george:-1"),
            [("em_alex", 0.5), ("bm_george", 0.5)],
        )

        class _FakeKokoro:
            def __init__(self) -> None:
                self.calls = 0

            def get_voice_style(self, name: str):
                self.calls += 1
                return [1.0, 0.0] if name == "em_alex" else [0.0, 1.0]

        sq = SpeechQueue(earcons=False)
        fake = _FakeKokoro()
        self.assertEqual(sq._resolve_kokoro_voice(fake, "em_alex"), "em_alex")
        self.assertEqual(fake.calls, 0)

        vec1 = sq._resolve_kokoro_voice(fake, "em_alex:0.75,bm_george:0.25")
        vec2 = sq._resolve_kokoro_voice(fake, "em_alex:0.75,bm_george:0.25")
        self.assertAlmostEqual(vec1[0], 0.75)
        self.assertAlmostEqual(vec1[1], 0.25)
        self.assertEqual(vec1, vec2)
        self.assertEqual(fake.calls, 2)  # segunda llamada vino de caché

    def test_check_piper_requires_onnx_json_and_wav_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_bin = base / "piper.exe"
            fake_bin.write_bytes(b"bin")
            onnx = base / "es_ES-davefx-medium.onnx"
            onnx.write_bytes(b"onnx")

            sq_missing = SpeechQueue(piper_bin=str(fake_bin), piper_voice_model=str(onnx))
            self.assertFalse(sq_missing._piper_ok)

            json_cfg = base / "es_ES-davefx-medium.onnx.json"
            json_cfg.write_text("{}", encoding="utf-8")
            sq_ok = SpeechQueue(piper_bin=str(fake_bin), piper_voice_model=str(onnx))
            self.assertTrue(sq_ok._piper_ok)

        wav_data = _samples_to_wav_bytes([0.0, 0.5, -0.5], 22050)
        with wave.open(io.BytesIO(wav_data), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 22050)
            self.assertEqual(wf.getnframes(), 3)

    def test_piper_prosody_cmd_and_kokoro_detection(self) -> None:
        sq_default = SpeechQueue()
        self.assertEqual(sq_default.active_engine, "pyttsx3")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_bin = base / "piper.exe"
            fake_bin.write_bytes(b"bin")
            onnx = base / "es_MX-ald-medium.onnx"
            onnx.write_bytes(b"onnx")
            (base / "es_MX-ald-medium.onnx.json").write_text("{}", encoding="utf-8")

            sq = SpeechQueue(
                piper_bin=str(fake_bin),
                piper_voice_model=str(onnx),
                piper_length_scale=1.08,
                piper_noise_scale=0.52,
                piper_noise_w=0.72,
                piper_sentence_silence=0.30,
            )
            self.assertEqual(sq.active_engine, "piper")
            cmd = sq._build_piper_cmd(base / "out.wav")
            self.assertIn("--length_scale", cmd)
            self.assertIn("1.08", cmd)
            self.assertIn("--noise_scale", cmd)
            self.assertIn("0.52", cmd)
            self.assertIn("--noise_w", cmd)
            self.assertIn("0.72", cmd)
            self.assertIn("--sentence_silence", cmd)
            self.assertIn("0.30", cmd)
            self.assertNotIn("--speaker", cmd)

            sq_spk = SpeechQueue(
                piper_bin=str(fake_bin),
                piper_voice_model=str(onnx),
                piper_speaker="2",
            )
            cmd_spk = sq_spk._build_piper_cmd(base / "out.wav")
            self.assertIn("--speaker", cmd_spk)
            self.assertIn("2", cmd_spk)


if __name__ == "__main__":
    unittest.main()
