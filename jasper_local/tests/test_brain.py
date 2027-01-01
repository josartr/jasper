import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator

from config import JasperConfig
from core.brain import JasperBrain, prune_history_tool_safe
from core.memory import JasperMemory
from core.llm_client import StreamChunk, ThinkTagSplitter


class _FakeLLMClient:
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
            fake = _FakeLLMClient(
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
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="s1")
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
            fake = _FakeLLMClient([repeat_call, repeat_call, repeat_call, repeat_call])
            try:
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="loop")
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

            class _WarmFake(_FakeLLMClient):
                def warmup_model(self, model_name: str) -> bool:
                    warmed.append(model_name)
                    return True

            fake = _WarmFake(
                [
                    [StreamChunk(content="Ok.", done=True, eval_count=2)],
                    [StreamChunk(content="Pensado.", done=True, eval_count=2)],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="single")
                self.assertTrue(brain.warmup(async_bg=False))
                self.assertEqual(warmed, ["jasper-qwen3-vl"])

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

    def test_auto_episode_on_multi_tool_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(db_path=root / "m.db", workspace_dir=root / "ws")
            mem = JasperMemory(cfg.db_path)
            fake = _FakeLLMClient(
                [
                    [
                        StreamChunk(
                            tool_calls=[
                                {"type": "function", "function": {"name": "estado_sistema", "arguments": {}}},
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "gestionar_archivo",
                                        "arguments": {"accion": "listar", "ruta": ""},
                                    },
                                },
                            ],
                            done=True,
                        )
                    ],
                    [StreamChunk(content="Diagnóstico completado sin anomalías.", done=True)],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="ep1")
                res = brain.procesar_turno("Revisa estado y lista el workspace")
                self.assertEqual(res.metrics["tool_calls_count"], 2)
                episodes = mem.listar_episodios()
                self.assertEqual(len(episodes), 1)
                self.assertIn("estado_sistema", episodes[0]["tags"])
                self.assertIn("gestionar_archivo", episodes[0]["tags"])
                self.assertEqual(episodes[0]["outcome"], "completed")
            finally:
                mem.cerrar()

    def test_recovery_hint_injected_and_skipped_on_security_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(db_path=root / "m.db", workspace_dir=root / "ws")
            mem = JasperMemory(cfg.db_path)
            fake = _FakeLLMClient(
                [
                    # Turno 1: archivo inexistente -> debe recibir hint de recuperación en ronda 2
                    [
                        StreamChunk(
                            tool_calls=[
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "gestionar_archivo",
                                        "arguments": {"accion": "leer", "ruta": "no_existe_123.py"},
                                    },
                                }
                            ],
                            done=True,
                        )
                    ],
                    [StreamChunk(content="Ruta corregida.", done=True)],
                    # Turno 2: sobrescritura protegida -> bloqueo de seguridad, SIN hint
                    [
                        StreamChunk(
                            tool_calls=[
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "parchear_archivo",
                                        "arguments": {
                                            "ruta": "src/pipeline.cpp",
                                            "buscar": "  std::vector<TelemetryFrame> buffer_;\n}\n\nint main()",
                                            "reemplazar": "  std::vector<TelemetryFrame> buffer_;\n};\n\nint main()",
                                        },
                                    },
                                }
                            ],
                            done=True,
                        )
                    ],
                    [StreamChunk(content="Esperando confirmación explícita.", done=True)],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="rec1")
                brain.procesar_turno("Lee no_existe_123.py")
                round2_msgs = fake.calls[1]["messages"]
                tool_msgs_1 = [m for m in round2_msgs if m.get("role") == "tool"]
                self.assertTrue(tool_msgs_1)
                self.assertIn("[Sugerencia interna de recuperación]:", tool_msgs_1[-1]["content"])

                # Segundo turno: bloqueo de seguridad (parchear_archivo tiene 1 ocurrencia)
                res_blk = brain.procesar_turno("Parchea pipeline.cpp")
                self.assertIsNotNone(res_blk.pending_confirmation)
                # En fake.calls[3] está la ronda posterior al bloqueo
                round2_blk_msgs = fake.calls[3]["messages"]
                tool_msgs_2 = [m for m in round2_blk_msgs if m.get("role") == "tool"]
                self.assertIn("bloqueado_por_protocolo_de_seguridad", tool_msgs_2[-1]["content"])
                self.assertNotIn("[Sugerencia interna de recuperación]:", tool_msgs_2[-1]["content"])
            finally:
                mem.cerrar()

    def test_kv_stable_system_prompt_and_ephemeral_memory_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(db_path=root / "m.db", workspace_dir=root / "ws")
            mem = JasperMemory(cfg.db_path)
            mem.guardar_hecho("Arturo vive en Santiago de Chile", category="perfil", pinned=True)
            mem.guardar_hecho("El router de la oficina usa la red 192.168.10.1", category="red")
            mem.guardar_episodio(
                session_id="prev-session",
                title="Revisión de router",
                summary="Se reviso el router de la oficina y se reinicio la interfaz WAN",
                outcome="completed",
                tags=["router", "red"],
            )
            fake = _FakeLLMClient(
                [
                    [StreamChunk(content="Entendido, revisaré el router.", done=True)],
                    [StreamChunk(content="Sin más novedades.", done=True)],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="kv1")
                brain.procesar_turno("Revisa qué sabemos del router de la oficina")
                sys_turn1 = brain.historial[0]["content"]
                sent_turn1_msgs = fake.calls[0]["messages"]
                sent_user_1 = [m for m in sent_turn1_msgs if m.get("role") == "user"][-1]["content"]

                self.assertIn("Santiago de Chile", sys_turn1)
                self.assertNotIn("192.168.10.1", sys_turn1)
                self.assertIn("[CONTEXTO DEL TURNO — efímero]", sent_user_1)
                self.assertIn("192.168.10.1", sent_user_1)
                self.assertIn("interfaz WAN", sent_user_1)

                brain.procesar_turno("Gracias, todo claro")
                sys_turn2 = brain.historial[0]["content"]
                self.assertEqual(sys_turn1, sys_turn2)

                # Ni self.historial ni SQLite deben contener el bloque efímero
                for msg in brain.historial:
                    if msg.get("role") == "user":
                        self.assertNotIn("[CONTEXTO DEL TURNO — efímero]", str(msg.get("content") or ""))
                persisted = mem.cargar_historial("kv1")
                for msg in persisted:
                    if msg.get("role") == "user":
                        self.assertNotIn("[CONTEXTO DEL TURNO — efímero]", str(msg.get("content") or ""))
            finally:
                mem.cerrar()

    def test_voice_turn_keeps_user_prompt_clean_and_skips_proactive_alerts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(db_path=root / "m.db", workspace_dir=root / "ws")
            mem = JasperMemory(cfg.db_path)
            mem.registrar_alerta("disk_high", "warning", "Disco sostenida en 93.4% (umbral 90%).")
            fake = _FakeLLMClient(
                [
                    [StreamChunk(content="Sin eventos registrados.", done=True)],
                    [StreamChunk(content="En línea.", done=True)],
                ]
            )
            try:
                brain = JasperBrain(memory=mem, config=cfg, llm_client=fake, session_id="voice_clean")
                brain.procesar_turno("revisa mi calendario", modo_voz=True)
                sys_1 = brain.historial[0]["content"]
                sent_user_1 = [m for m in fake.calls[0]["messages"] if m.get("role") == "user"][-1]["content"]

                self.assertIn("CONTEXTO OPERATIVO DEL DÍA", sys_1)
                self.assertIn("CAPACIDADES REALES ACTUALES", sys_1)
                self.assertIn("REGLA DE EJECUCIÓN REAL", sys_1)
                self.assertTrue(sent_user_1.startswith("revisa mi calendario"))
                self.assertNotIn("[MODO VOZ:", sent_user_1)
                self.assertNotIn("ALERTAS PROACTIVAS ACTIVAS", sent_user_1)
                self.assertNotIn("93.4%", sent_user_1)
                opts = fake.calls[0]["options"]
                for key in ("top_p", "top_k", "repeat_penalty", "presence_penalty"):
                    self.assertIn(key, opts)

                brain.procesar_turno("como estas", modo_voz=True)
                sys_2 = brain.historial[0]["content"]
                self.assertEqual(sys_1, sys_2)
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
