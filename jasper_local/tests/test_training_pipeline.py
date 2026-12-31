import json
import tempfile
import unittest
from pathlib import Path

from tools import build_default_registry
from training.dataset_builder import MULETILLAS_PROHIBIDAS, construir_dataset
from training.evaluate_ollama import load_cases, score_case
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
            valid_tools = set(reg.names())

            stats = construir_dataset(
                seed_path=TRAINING_DIR / "seed_dataset.jsonl",
                dpo_seed_path=TRAINING_DIR / "dpo_seed.jsonl",
                raw_path=Path(tmp) / "empty.jsonl",
                output_path=Path(tmp) / "final.jsonl",
                train_path=Path(tmp) / "train.jsonl",
                val_path=Path(tmp) / "val.jsonl",
                dpo_out_path=Path(tmp) / "dpo.jsonl",
            )
            self.assertGreaterEqual(stats["total_final"], 100)
            self.assertEqual(stats["descartados"], 0)
            self.assertGreater(stats["train_split"], stats["val_split"])
            self.assertGreater(stats["val_split"], 5)
            self.assertGreaterEqual(stats["dpo_total"], 15)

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


if __name__ == "__main__":
    unittest.main()
