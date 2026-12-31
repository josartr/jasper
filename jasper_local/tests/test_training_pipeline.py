import json
import tempfile
import unittest
from pathlib import Path

from core.ollama_client import OllamaResponse
from tools import build_default_registry
from training.dataset_builder import MULETILLAS_PROHIBIDAS, construir_dataset
from training.evaluate_ollama import evaluate_models, load_cases, score_case
from training.pii_redactor import redact_text
from training.prompt_format import format_qwen3_chatml, get_canonical_tools, render_modelfile

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"


class TrainingPipelineTests(unittest.TestCase):
    def test_pii_redactor_scrubs_secrets_and_paths(self) -> None:
        sample = (
            "key=sk-1234567890abcdefghijklmnop "
            "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 "
            "user@example.com "
            r"C:\Users\Arturo\Desktop\notes.txt"
        )
        cleaned = redact_text(sample)
        self.assertNotIn("sk-1234567890", cleaned)
        self.assertNotIn("ghp_ABCDEFG", cleaned)
        self.assertNotIn("user@example.com", cleaned)
        self.assertNotIn("Arturo", cleaned)
        self.assertIn("<USER>", cleaned)

    def test_prompt_format_and_modelfile_alignment(self) -> None:
        tools = get_canonical_tools()
        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Estado"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "estado_sistema", "arguments": {}}}]},
            {"role": "tool", "tool_name": "estado_sistema", "content": "CPU 10%"},
            {"role": "assistant", "content": "Nominal."},
        ]
        txt = format_qwen3_chatml(msgs, tools=tools)
        self.assertIn("<tools>", txt)
        self.assertIn("<tool_call>", txt)
        self.assertIn("<tool_response>", txt)
        self.assertIn('"name": "estado_sistema", "result": "CPU 10%"', txt)

        mf = render_modelfile()
        self.assertIn("FROM ./jasper-qwen3-vl-q4_k_m.gguf", mf)
        self.assertIn("tool_response", mf)
        self.assertIn("J.A.S.P.E.R.", mf)

    def test_seed_datasets_and_eval_cases_are_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = build_default_registry(Path(tmp))
            valid_specs = {spec.name: spec for spec in reg.all_specs()}
            valid_tools = set(valid_specs.keys())

            stats = construir_dataset(
                seed_path=TRAINING_DIR / "seed_dataset.jsonl",
                dpo_seed_path=TRAINING_DIR / "dpo_seed.jsonl",
                raw_path=Path(tmp) / "empty.jsonl",
                output_path=Path(tmp) / "final.jsonl",
                train_path=Path(tmp) / "train.jsonl",
                val_path=Path(tmp) / "val.jsonl",
                dpo_out_path=Path(tmp) / "dpo.jsonl",
            )
            self.assertGreaterEqual(stats["total_final"], 450)
            self.assertEqual(stats["descartados"], 0)
            self.assertEqual(stats["total_final"], stats["seed_leidos"])
            self.assertGreater(stats["train_split"], stats["val_split"])
            self.assertGreater(stats["val_split"], 50)
            self.assertGreaterEqual(stats["dpo_total"], 85)
            self.assertGreaterEqual(stats["con_tool_calls"], 220)
            replay_ratio = (stats["total_final"] - stats["con_tool_calls"]) / stats["total_final"]
            self.assertGreaterEqual(replay_ratio, 0.25)

            # Verificar cobertura del 100% de herramientas registradas y argumentos válidos
            used_tools: set[str] = set()
            for line in (TRAINING_DIR / "seed_dataset.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                conv = json.loads(line)
                for msg in conv["messages"]:
                    for call in msg.get("tool_calls") or []:
                        fn = call["function"]
                        used_tools.add(fn["name"])
                        ok, err = valid_specs[fn["name"]].validate_args(fn.get("arguments", {}))
                        self.assertTrue(ok, f"Argumentos inválidos en {fn['name']}: {err}")
            self.assertEqual(used_tools, valid_tools)

        cases = load_cases(TRAINING_DIR / "evaluation_cases.jsonl")
        self.assertGreaterEqual(len(cases), 18)
        for case in cases:
            if case.get("expected_tool"):
                self.assertIn(case["expected_tool"], valid_tools)

    def test_score_case_checks_tools_and_fillers(self) -> None:
        case = {"id": "t1", "expected_tool": "estado_sistema", "required_args": []}
        ok = score_case(case, "Procediendo.", [{"function": {"name": "estado_sistema", "arguments": {}}}])
        self.assertTrue(ok["passed"])

        bad = score_case(case, "¡Hola! Claro que sí.", [])
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["checks"]["no_filler"])
        self.assertFalse(bad["checks"]["expected_tool"])

    def test_colab_notebook_valid_json_structure(self) -> None:
        nb_path = TRAINING_DIR / "jasper_qlora_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)

    def test_dpo_seed_contains_no_fillers_in_chosen(self) -> None:
        lines = (TRAINING_DIR / "dpo_seed.jsonl").read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            item = json.loads(line)
            chosen = item["chosen"][0]["content"].lower()
            for filler in MULETILLAS_PROHIBIDAS:
                self.assertNotIn(filler, chosen)

    def test_render_modelfile_includes_mmproj(self) -> None:
        mf = render_modelfile(
            gguf_filename="./model.gguf",
            mmproj_filename="./mmproj.gguf",
        )
        self.assertIn("FROM ./model.gguf\nFROM ./mmproj.gguf", mf)

    def test_evaluate_models_order_unload_and_error_isolation(self) -> None:
        events: list[str] = []

        class _FakeEvalClient:
            def chat(self, *, model: str, messages, tools=None, options=None, keep_alive="15m", think=None):
                events.append(f"chat:{model}:{messages[-1]['content']}:think={think}")
                if model == "m1" and messages[-1]["content"] == "p2":
                    raise RuntimeError("timed out")
                return OllamaResponse(content="Sistemas nominales.", eval_count=3)

            def unload_model(self, model_name: str) -> None:
                events.append(f"unload:{model_name}")

        cases = [
            {"id": "c1", "prompt": "p1", "rubric": "r1"},
            {"id": "c2", "prompt": "p2", "rubric": "r2"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "eval.json"
            report = evaluate_models(
                cases,
                ["m1", "m2"],
                out_path,
                client=_FakeEvalClient(),  # type: ignore[arg-type]
                think=False,
            )
            self.assertEqual(
                events,
                [
                    "chat:m1:p1:think=False",
                    "chat:m1:p2:think=False",
                    "unload:m1",
                    "chat:m2:p1:think=False",
                    "chat:m2:p2:think=False",
                ],
            )
            self.assertEqual(report["summary"]["m1"]["passed"], 1)
            self.assertEqual(report["summary"]["m1"]["errors"], 1)
            self.assertEqual(report["summary"]["m2"]["passed"], 2)
            self.assertEqual(report["summary"]["m2"]["errors"], 0)
            self.assertIn("error", report["cases"][1]["models"]["m1"])


if __name__ == "__main__":
    unittest.main()
