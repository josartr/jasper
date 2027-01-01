import unittest

from config import JasperConfig, build_system_prompt, SYSTEM_PROMPT


class ConfigTests(unittest.TestCase):
    def test_rejects_remote_llm_url(self) -> None:
        with self.assertRaises(ValueError):
            JasperConfig(llm_url="https://example.com:8080")

    def test_remote_llm_requires_flag_https_and_api_key(self) -> None:
        with self.assertRaises(ValueError):
            JasperConfig(llm_url="http://demo.trycloudflare.com", allow_remote_llm=True, llm_api_key="sk-x")
        with self.assertRaises(ValueError):
            JasperConfig(llm_url="https://demo.trycloudflare.com", allow_remote_llm=True, llm_api_key="")
        cfg = JasperConfig(
            llm_url="https://demo.trycloudflare.com/v1",
            allow_remote_llm=True,
            llm_api_key="sk-x",
        )
        self.assertEqual(cfg.llm_url, "https://demo.trycloudflare.com")
        self.assertTrue(cfg.allow_remote_llm)
        self.assertEqual(cfg.llm_api_key, "sk-x")

    def test_accepts_localhost_variants_and_strips_v1(self) -> None:
        for host in ("http://127.0.0.1:8080", "http://localhost:8080", "http://[::1]:8080"):
            cfg = JasperConfig(llm_url=host)
            self.assertEqual(cfg.llm_url, host)
        self.assertEqual(JasperConfig(llm_url="http://127.0.0.1:8080/v1").llm_url, "http://127.0.0.1:8080")

    def test_build_system_prompt_injects_context(self) -> None:
        prompt = build_system_prompt(
            memory_facts=[{"category": "proyecto", "key": "gpu", "content": "Colab T4"}],
            session_summary="Revisamos pipeline.cpp",
            proactive_alerts=[{"severity": "warning", "message": "RAM 90%"}],
            voice_mode=True,
        )
        self.assertIn(SYSTEM_PROMPT, prompt)
        self.assertIn("Colab T4", prompt)
        self.assertIn("Revisamos pipeline.cpp", prompt)
        self.assertIn("RAM 90%", prompt)
        self.assertIn("MODO VOZ ACTIVO", prompt)

    def test_single_model_defaults_and_tool_selection_validation(self) -> None:
        cfg = JasperConfig()
        self.assertFalse(hasattr(cfg, "fast_model"))
        self.assertEqual(cfg.model, "jasper-qwen3-vl")
        self.assertTrue(cfg.auto_start_llm)
        self.assertFalse(cfg.think_by_default)
        self.assertTrue(cfg.warmup_on_start)
        self.assertEqual(cfg.tool_selection_mode, "smart")
        self.assertEqual(cfg.num_predict, 1024)
        self.assertEqual(JasperConfig(tool_selection_mode="ALL").tool_selection_mode, "all")
        with self.assertRaises(ValueError):
            JasperConfig(tool_selection_mode="invalid")

    def test_build_system_prompt_runtime_context(self) -> None:
        from datetime import datetime, timezone
        from pathlib import Path

        fixed = datetime(2026, 5, 14, 15, 30, tzinfo=timezone.utc)
        ws = Path("/tmp/jasper-ws-test")
        with_ctx = build_system_prompt(workspace_dir=ws, now=fixed)
        self.assertIn("CONTEXTO OPERATIVO ACTUAL", with_ctx)
        self.assertIn("2026-05-14 15:30", with_ctx)
        self.assertIn("jueves", with_ctx)
        self.assertIn("Sistema operativo:", with_ctx)
        self.assertIn(str(ws), with_ctx)

        without_ctx = build_system_prompt(include_runtime_context=False, workspace_dir=ws, now=fixed)
        self.assertNotIn("CONTEXTO OPERATIVO ACTUAL", without_ctx)
        self.assertNotIn(str(ws), without_ctx)


if __name__ == "__main__":
    unittest.main()
