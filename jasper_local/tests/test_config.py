import unittest

from config import JasperConfig, build_system_prompt, SYSTEM_PROMPT


class ConfigTests(unittest.TestCase):
    def test_rejects_remote_ollama_host(self) -> None:
        with self.assertRaises(ValueError):
            JasperConfig(ollama_host="https://example.com:11434")

    def test_accepts_localhost_variants(self) -> None:
        for host in ("http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"):
            cfg = JasperConfig(ollama_host=host)
            self.assertEqual(cfg.ollama_host, host)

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
        self.assertFalse(cfg.think_by_default)
        self.assertTrue(cfg.warmup_on_start)
        self.assertEqual(cfg.tool_selection_mode, "smart")
        self.assertEqual(cfg.num_predict, 1024)
        self.assertEqual(JasperConfig(tool_selection_mode="ALL").tool_selection_mode, "all")
        with self.assertRaises(ValueError):
            JasperConfig(tool_selection_mode="invalid")


if __name__ == "__main__":
    unittest.main()
