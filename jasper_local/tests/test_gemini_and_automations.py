from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from config import JasperConfig
from core.automations import run_automation_routine
from core.events import EventBus
from core.gemini_client import (
    GeminiClient,
    _convert_messages_to_gemini,
    _convert_tools_to_gemini,
    _sanitize_schema_for_gemini,
)
from core.llama_runtime import LlamaServerManager
from core.llm_client import StreamChunk
from core.memory import JasperMemory
from core.policy import PolicyEngine
from daemon.proactive import ProactiveDaemon
from tools import ToolContext, ToolRegistry
from tools.automation_tools import register_automation_tools


class _FakeSSEResp(io.BytesIO):
    def __init__(self, lines: list[bytes]) -> None:
        super().__init__(b"".join(lines))
        self.status = 200

    def __enter__(self) -> "_FakeSSEResp":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _FakeLLM:
    def __init__(self, reply: str = "Briefing completado.") -> None:
        self.reply = reply

    def embed(self, text: str, model: str = "") -> list[float] | None:
        return None

    def chat_stream(self, **kwargs):
        yield StreamChunk(content=self.reply, done=True, prompt_eval_count=20, eval_count=6)


class GeminiAndAutomationsTests(unittest.TestCase):
    def test_sanitize_schema_and_convert_tools(self) -> None:
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "gestionar_correo",
                    "description": "Gestiona correos",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "accion": {
                                "type": "string",
                                "enum": ["leer", "borrador"],
                                "default": "leer",
                                "title": "Acción",
                            }
                        },
                        "required": ["accion"],
                    },
                },
            }
        ]
        sanitized = _sanitize_schema_for_gemini(raw_tools[0]["function"]["parameters"])
        self.assertNotIn("additionalProperties", sanitized)
        self.assertNotIn("$schema", sanitized)
        self.assertNotIn("default", sanitized["properties"]["accion"])
        self.assertEqual(sanitized["required"], ["accion"])

        gem_tools = _convert_tools_to_gemini(raw_tools)
        self.assertEqual(len(gem_tools), 1)
        decl = gem_tools[0]["functionDeclarations"][0]
        self.assertEqual(decl["name"], "gestionar_correo")
        self.assertIn("parameters", decl)

    def test_convert_messages_multimodal_thought_signature_and_merge_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "screen.png"
            img.write_bytes(b"PNGDATA")
            msgs = [
                {"role": "system", "content": "SYS_1"},
                {"role": "system", "content": "SYS_2"},
                {"role": "user", "content": "Revisa esto", "images": [str(img)]},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {"name": "estado_sistema", "arguments": {}},
                            "thought_signature": "sig_abc",
                        },
                        {
                            "function": {"name": "gestionar_agenda", "arguments": {"accion": "hoy"}},
                        },
                    ],
                },
                {"role": "tool", "tool_name": "estado_sistema", "content": "CPU 10%"},
                {"role": "tool", "tool_name": "gestionar_agenda", "content": "Sin eventos"},
            ]
            sys_inst, contents = _convert_messages_to_gemini(msgs)
            assert sys_inst is not None
            self.assertEqual(sys_inst["parts"][0]["text"], "SYS_1\n\nSYS_2")
            self.assertEqual(contents[0]["role"], "user")
            self.assertEqual(contents[0]["parts"][0], {"text": "Revisa esto"})
            self.assertEqual(contents[0]["parts"][1]["inlineData"]["mimeType"], "image/png")
            self.assertEqual(contents[1]["role"], "model")
            self.assertEqual(contents[1]["parts"][0]["thoughtSignature"], "sig_abc")
            # Los dos mensajes tool consecutivos deben fusionarse en un solo turno user
            self.assertEqual(len(contents), 3)
            self.assertEqual(contents[2]["role"], "user")
            self.assertEqual(len(contents[2]["parts"]), 2)
            self.assertEqual(contents[2]["parts"][0]["functionResponse"]["name"], "estado_sistema")
            self.assertEqual(contents[2]["parts"][1]["functionResponse"]["name"], "gestionar_agenda")

    def test_gemini_sse_stream_thinking_tool_calls_and_pro_vs_flash(self) -> None:
        captured_payloads: list[dict] = []
        captured_headers: list[str] = []

        sse = [
            b'data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"planificando "}]}}]}\n\n',
            b'data: {"candidates":[{"content":{"parts":[{"text":"Revisando."}]}}]}\n\n',
            b'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"estado_sistema","args":{"corto":true}},"thoughtSignature":"sig_99"}]}}],"usageMetadata":{"promptTokenCount":45,"candidatesTokenCount":12}}\n\n',
            b"data: [DONE]\n\n",
        ]

        def _fake_urlopen(req, timeout=None):
            captured_headers.append(req.get_header("X-goog-api-key") or "")
            if req.data:
                captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeSSEResp(sse)

        cli = GeminiClient(api_key="AIza-test-key", max_retries=0)
        with mock.patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
            resp_flash = cli.chat(
                model="gemini-2.5-flash",
                messages=[{"role": "user", "content": "estado"}],
                options={"temperature": 0.2, "top_p": 0.85, "top_k": 20, "repeat_penalty": 1.15, "num_predict": 256},
                think=False,
            )
            cli.chat(
                model="gemini-2.5-pro",
                messages=[{"role": "user", "content": "estado"}],
                think=False,
            )

        self.assertEqual(captured_headers[0], "AIza-test-key")
        self.assertEqual(resp_flash.thinking, "planificando ")
        self.assertEqual(resp_flash.content, "Revisando.")
        self.assertEqual(resp_flash.prompt_eval_count, 45)
        self.assertEqual(resp_flash.eval_count, 12)
        self.assertEqual(resp_flash.tool_calls[0]["function"]["name"], "estado_sistema")
        self.assertEqual(resp_flash.tool_calls[0]["thought_signature"], "sig_99")

        flash_gen = captured_payloads[0]["generationConfig"]
        self.assertNotIn("repeat_penalty", flash_gen)
        self.assertEqual(flash_gen["thinkingConfig"], {"thinkingBudget": 0})
        self.assertEqual(flash_gen["maxOutputTokens"], 256)

        pro_gen = captured_payloads[1].get("generationConfig", {})
        self.assertNotIn("thinkingConfig", pro_gen)

    def test_gemini_thinking_level_for_3x_and_legacy_25(self) -> None:
        captured_payloads: list[dict] = []
        sse = [
            b'data: {"candidates":[{"content":{"parts":[{"text":"OK."}]}}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        def _fake_urlopen(req, timeout=None):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeSSEResp(sse)

        sample_tools = [
            {
                "type": "function",
                "function": {
                    "name": "estado_sistema",
                    "description": "Estado",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        cli = GeminiClient(api_key="AIza-test-key", max_retries=0)
        with mock.patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
            # 0: 3.5-flash-lite sin tools, think=False -> minimal (sin thinkingBudget)
            cli.chat(model="gemini-3.5-flash-lite", messages=[{"role": "user", "content": "hola"}], think=False)
            # 1: 3.5-flash-lite con tools, think=False -> low (sin thinkingBudget)
            cli.chat(
                model="gemini-3.5-flash-lite",
                messages=[{"role": "user", "content": "estado"}],
                tools=sample_tools,
                think=False,
            )
            # 2: 3.5-flash-lite con think=True -> high + includeThoughts
            cli.chat(model="gemini-3.5-flash-lite", messages=[{"role": "user", "content": "analiza"}], think=True)
            # 3: 3.1-pro con think=False -> low
            cli.chat(model="gemini-3.1-pro", messages=[{"role": "user", "content": "resumen"}], think=False)
            # 4: legacy 2.5-flash con think=False -> thinkingBudget: 0
            cli.chat(model="gemini-2.5-flash", messages=[{"role": "user", "content": "hola"}], think=False)

        tc0 = captured_payloads[0]["generationConfig"]["thinkingConfig"]
        self.assertEqual(tc0, {"thinkingLevel": "minimal"})
        self.assertNotIn("thinkingBudget", tc0)

        tc1 = captured_payloads[1]["generationConfig"]["thinkingConfig"]
        self.assertEqual(tc1, {"thinkingLevel": "low"})
        self.assertNotIn("thinkingBudget", tc1)

        tc2 = captured_payloads[2]["generationConfig"]["thinkingConfig"]
        self.assertEqual(tc2, {"thinkingLevel": "high", "includeThoughts": True})
        self.assertNotIn("thinkingBudget", tc2)

        tc3 = captured_payloads[3]["generationConfig"]["thinkingConfig"]
        self.assertEqual(tc3, {"thinkingLevel": "low"})
        self.assertNotIn("thinkingBudget", tc3)

        tc4 = captured_payloads[4]["generationConfig"]["thinkingConfig"]
        self.assertEqual(tc4, {"thinkingBudget": 0})

    def test_gemini_config_validation_and_runtime_skips_llama(self) -> None:
        with self.assertRaises(ValueError):
            JasperConfig(llm_provider="gemini", gemini_api_key="")
        cfg = JasperConfig(
            llm_provider="gemini",
            gemini_api_key="AIza-secret",
            model="gemini-3.5-flash-lite",
        )
        mgr = LlamaServerManager(cfg)
        with mock.patch("core.llama_runtime.subprocess.Popen") as mocked_popen:
            ok, msg = mgr.ensure_started()
        self.assertTrue(ok)
        self.assertIn("Gemini", msg)
        mocked_popen.assert_not_called()

    def test_automations_crud_scheduler_tool_and_proactive_daemon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(
                db_path=root / "m.db",
                workspace_dir=root / "ws",
                llm_provider="gemini",
                gemini_api_key="AIza-secret",
            )
            mem = JasperMemory(cfg.db_path)
            bus = EventBus()
            events: list[str] = []
            bus.subscribe(lambda ev: events.append(ev.type))
            reg = ToolRegistry()

            def _runner(routine: dict) -> dict:
                return run_automation_routine(
                    routine,
                    config=cfg,
                    memory=mem,
                    registry=reg,
                    event_bus=bus,
                    llm_client=_FakeLLM("Resumen diario listo."),
                )

            register_automation_tools(reg, runner=_runner)
            handler = reg.get("gestionar_rutinas").handler
            ctx = ToolContext(session_id="auto_test", policy=PolicyEngine(), memory=mem, config=cfg)

            try:
                tpls = json.loads(handler({"accion": "plantillas"}, ctx))
                self.assertGreaterEqual(tpls["total"], 4)

                # Crear desde plantilla briefing_diario (daily_hhmm 08:00)
                created = json.loads(handler({"accion": "crear", "plantilla": "briefing_diario"}, ctx))
                self.assertTrue(created["creada"])
                rid = created["rutina"]["id"]

                # Antes de las 08:00 no dispara; después de las 08:00 dispara una sola vez al día
                early = datetime(2027, 1, 2, 7, 30, tzinfo=timezone.utc)
                late = datetime(2027, 1, 2, 9, 0, tzinfo=timezone.utc)
                self.assertEqual(mem.obtener_rutinas_pendientes(now_dt=early), [])
                self.assertEqual(len(mem.obtener_rutinas_pendientes(now_dt=late)), 1)

                mem.registrar_ejecucion_rutina(rid, "ok", "Hecho", run_at=late.isoformat())
                self.assertEqual(mem.obtener_rutinas_pendientes(now_dt=late + timedelta(hours=2)), [])

                # Crear rutina por intervalo de 15 min y disparar desde ProactiveDaemon
                int_r = json.loads(
                    handler(
                        {
                            "accion": "crear",
                            "nombre": "Monitor test",
                            "prompt": "Revisa estado",
                            "tipo_programacion": "interval_min",
                            "valor_programacion": "15",
                        },
                        ctx,
                    )
                )
                self.assertTrue(int_r["creada"])

                daemon = ProactiveDaemon(
                    config=cfg,
                    memory=mem,
                    event_bus=bus,
                    telemetry_fn=lambda: {
                        "cpu": {"usagePercent": 10},
                        "memory": {"usagePercent": 20},
                        "disk": {"usagePercent": 30},
                    },
                    automation_runner=_runner,
                )
                emitted = daemon.run_once(now_mono=100.0)
                self.assertTrue(any(a["source"] == "automation" for a in emitted))
                self.assertIn("automation_executed", events)

                # Ejecutar manualmente y eliminar
                ran = json.loads(handler({"accion": "ejecutar", "nombre": "Monitor test"}, ctx))
                self.assertTrue(ran["ok"])
                self.assertEqual(ran["summary"], "Resumen diario listo.")

                paused = json.loads(handler({"accion": "pausar", "nombre": "Monitor test"}, ctx))
                self.assertFalse(paused["rutina"]["enabled"])

                deleted = json.loads(handler({"accion": "eliminar", "nombre": "Monitor test"}, ctx))
                self.assertTrue(deleted["eliminada"])
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
