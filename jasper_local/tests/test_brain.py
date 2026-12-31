import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator

from config import JasperConfig
from core.brain import JasperBrain, prune_history_tool_safe
from core.memory import JasperMemory
from core.ollama_client import StreamChunk, ThinkTagSplitter


class _FakeOllamaClient:
    def __init__(self, scripted_rounds: list[list[StreamChunk]]) -> None:
        self._rounds = list(scripted_rounds)
        self.calls: list[dict[str, Any]] = []

    def embed(self, text: str, model: str = "") -> list[float] | None:
        return None

    def chat_stream(self, **kwargs: Any) -> Iterator[StreamChunk]:
        self.calls.append(kwargs)
        chunks = self._rounds.pop(0) if self._rounds else [StreamChunk(content="OK", done=True)]
        yield from chunks


class BrainTests(unittest.TestCase):
    def test_think_tag_splitter_streaming(self) -> None:
        sp = ThinkTagSplitter()
        v1, t1 = sp.feed("Inicio <thi")
        v2, t2 = sp.feed("nk>razonamiento interno</thi")
        v3, t3 = sp.feed("nk> Final.")
        vf, tf = sp.flush()
        self.assertEqual(v1 + v2 + v3 + vf, "Inicio  Final.")
        self.assertEqual(t1 + t2 + t3 + tf, "razonamiento interno")

    def test_prune_history_keeps_tool_pairs_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img1 = Path(tmp) / "i1.jpg"
            img2 = Path(tmp) / "i2.jpg"
            img3 = Path(tmp) / "i3.jpg"
            for p in (img1, img2, img3):
                p.write_bytes(b"jpg")

            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1", "images": [str(img1)]},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "a", "arguments": {}}}]},
                {"role": "tool", "tool_name": "a", "content": "r1"},
                {"role": "user", "content": "u2", "images": [str(img2)]},
                {"role": "user", "content": "u3", "images": [str(img3)]},
            ]
            kept, dropped, removed = prune_history_tool_safe(msgs, max_messages=3, max_images=1)
            self.assertNotEqual(kept[1]["role"], "tool")
            self.assertIn(str(img1), removed)
            self.assertIn(str(img2), removed)
            remaining_imgs = [p for m in kept for p in (m.get("images") or [])]
            self.assertEqual(remaining_imgs, [str(img3)])
            self.assertTrue(len(dropped) >= 1)

    def test_brain_tool_call_and_pii_redacted_training_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(
                db_path=root / "m.db",
                raw_logs_path=root / "raw.jsonl",
                workspace_dir=root / "ws",
                enable_training_logs=True,
                redact_pii_in_logs=True,
            )
            mem = JasperMemory(cfg.db_path)
            fake = _FakeOllamaClient(
                [
                    [
                        StreamChunk(
                            thinking="necesito telemetria",
                            tool_calls=[{"type": "function", "function": {"name": "estado_sistema", "arguments": {}}}],
                            done=True,
                            eval_count=8,
                        )
                    ],
                    [
                        StreamChunk(content="CPU nominal.", done=True, eval_count=6)
                    ],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, ollama_client=fake, session_id="s1")
                res = brain.procesar_turno("Revisa estado con clave sk-1234567890abcdef123456")
                self.assertEqual(res.reply, "CPU nominal.")
                self.assertEqual(res.thinking, "necesito telemetria")
                self.assertEqual(len(res.tool_traces), 1)
                self.assertEqual(res.tool_traces[0]["name"], "estado_sistema")

                raw_text = cfg.raw_logs_path.read_text(encoding="utf-8")
                rec = json.loads(raw_text.strip())
                self.assertFalse(rec["approved"])
                self.assertNotIn("sk-1234567890abcdef123456", raw_text)
                self.assertIn("[REDACTED_API_KEY]", raw_text)
            finally:
                mem.cerrar()

    def test_brain_loop_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(db_path=root / "m.db", workspace_dir=root / "ws", max_tool_rounds=6)
            mem = JasperMemory(cfg.db_path)
            repeat_call = [
                StreamChunk(
                    tool_calls=[{"type": "function", "function": {"name": "estado_sistema", "arguments": {}}}],
                    done=True,
                )
            ]
            fake = _FakeOllamaClient([repeat_call, repeat_call, repeat_call, repeat_call])
            try:
                brain = JasperBrain(memory=mem, config=cfg, ollama_client=fake, session_id="loop")
                res = brain.procesar_turno("loop")
                self.assertIn("bucle repetitivo", res.reply.lower())
            finally:
                mem.cerrar()

    def test_single_model_think_num_predict_smart_tools_and_warmup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(
                db_path=root / "m.db",
                workspace_dir=root / "ws",
                model="jasper-qwen3-vl",
                think_by_default=False,
                tool_selection_mode="smart",
                num_predict=512,
            )
            mem = JasperMemory(cfg.db_path)
            warmed: list[str] = []

            class _WarmFake(_FakeOllamaClient):
                def warmup_model(self, model_name: str, keep_alive: str = "15m") -> bool:
                    warmed.append(f"{model_name}:{keep_alive}")
                    return True

            fake = _WarmFake(
                [
                    [StreamChunk(content="Ok.", done=True, eval_count=2)],
                    [StreamChunk(content="Pensado.", done=True, eval_count=2)],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, ollama_client=fake, session_id="single")
                self.assertTrue(brain.warmup(async_bg=False))
                self.assertEqual(warmed, ["jasper-qwen3-vl:15m"])

                # En modo voz usa el mismo modelo único, think=False y solo core tools
                res1 = brain.procesar_turno("¿estás ahí?", modo_voz=True)
                self.assertEqual(res1.model_used, "jasper-qwen3-vl")
                call1 = fake.calls[0]
                self.assertEqual(call1["model"], "jasper-qwen3-vl")
                self.assertFalse(call1["think"])
                self.assertEqual(call1["options"]["num_predict"], 512)
                self.assertEqual(len(call1["tools"]), 4)

                # Override explícito think=True + categoría git
                res2 = brain.procesar_turno("revisa git status", think=True)
                self.assertEqual(res2.model_used, "jasper-qwen3-vl")
                call2 = fake.calls[1]
                self.assertTrue(call2["think"])
                names2 = {t["function"]["name"] for t in call2["tools"]}
                self.assertIn("gestionar_git", names2)
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
