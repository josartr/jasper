import json
import tempfile
import unittest
from pathlib import Path

from core.llm_client import LLMResponse
from tools import build_default_registry
from training.dataset_builder import MULETILLAS_PROHIBIDAS, construir_dataset
from training.evaluate_model import evaluate_models, load_cases, score_case
from training.pii_redactor import redact_text
from training.prompt_format import format_qwen3_chatml, get_canonical_tools, render_runtime_config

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

    def test_prompt_format_and_runtime_config_alignment(self) -> None:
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

        rc = render_runtime_config()
        self.assertEqual(rc["engine"], "llama.cpp")
        self.assertEqual(rc["alias"], "jasper-qwen3-vl")
        self.assertEqual(rc["model_file"], "./jasper-qwen3-vl-q4_k_m.gguf")
        self.assertTrue(rc["jinja"])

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
        self.assertGreaterEqual(len(cases), 30)
        with tempfile.TemporaryDirectory() as tmp:
            reg = build_default_registry(Path(tmp))
            for case in cases:
                if case.get("expected_tool"):
                    self.assertIn(case["expected_tool"], valid_tools)
                    smart_names = {
                        s["function"]["name"]
                        for s in reg.select_tools_for_query(case["prompt"], mode="smart")
                    }
                    self.assertIn(
                        case["expected_tool"],
                        smart_names,
                        f"El caso '{case['id']}' no activa '{case['expected_tool']}' bajo tool_selection='smart'",
                    )

    def test_score_case_checks_tools_and_fillers(self) -> None:
        case = {"id": "t1", "expected_tool": "estado_sistema", "required_args": []}
        ok = score_case(case, "Procediendo.", [{"function": {"name": "estado_sistema", "arguments": {}}}])
        self.assertTrue(ok["passed"])

        bad = score_case(case, "¡Hola! Claro que sí.", [])
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["checks"]["no_filler"])
        self.assertFalse(bad["checks"]["expected_tool"])

        req_any_case = {
            "id": "r1",
            "expected_tool": "gestionar_recordatorio",
            "required_args": ["accion", "titulo"],
            "required_args_any": ["en_minutos", "fecha_iso"],
        }
        ok_rel = score_case(
            req_any_case,
            "Programado.",
            [{"function": {"name": "gestionar_recordatorio", "arguments": {"accion": "crear", "titulo": "Build", "en_minutos": 45}}}],
        )
        self.assertTrue(ok_rel["passed"])
        bad_rel = score_case(
            req_any_case,
            "Programado.",
            [{"function": {"name": "gestionar_recordatorio", "arguments": {"accion": "crear", "titulo": "Build"}}}],
        )
        self.assertFalse(bad_rel["passed"])
        self.assertFalse(bad_rel["checks"]["required_args_any"])

    def test_colab_notebook_valid_json_structure(self) -> None:
        nb_path = TRAINING_DIR / "jasper_qlora_colab.ipynb"
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 7)
        for token in ("MODEL_SIZE", "GPU_PRESET", "SAVE_TO_DRIVE", "unsloth_zoo", "--use-rslora"):
            self.assertIn(token, raw)

    def test_serve_colab_notebook_valid_json_structure(self) -> None:
        nb_path = TRAINING_DIR / "jasper_serve_colab.ipynb"
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        for token in ("cloudflared", "llama-server", "JASPER_ALLOW_REMOTE_LLM", "JASPER_LLM_API_KEY"):
            self.assertIn(token, raw)

    def test_dpo_seed_contains_no_fillers_in_chosen(self) -> None:
        lines = (TRAINING_DIR / "dpo_seed.jsonl").read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            item = json.loads(line)
            chosen = item["chosen"][0]["content"].lower()
            for filler in MULETILLAS_PROHIBIDAS:
                self.assertNotIn(filler, chosen)

    def test_render_runtime_config_includes_mmproj(self) -> None:
        rc = render_runtime_config(
            gguf_filename="./model.gguf",
            mmproj_filename="./mmproj.gguf",
        )
        self.assertEqual(rc["model_file"], "./model.gguf")
        self.assertEqual(rc["mmproj_file"], "./mmproj.gguf")

    def test_evaluate_models_order_and_error_isolation(self) -> None:
        events: list[str] = []

        class _FakeEvalClient:
            def chat(self, *, model: str, messages, tools=None, options=None, think=None):
                events.append(f"chat:{model}:{messages[-1]['content']}:think={think}")
                if model == "m1" and messages[-1]["content"] == "p2":
                    raise RuntimeError("timed out")
                return LLMResponse(content="Sistemas nominales.", eval_count=3)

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
                    "chat:m2:p1:think=False",
                    "chat:m2:p2:think=False",
                ],
            )
            self.assertEqual(report["summary"]["m1"]["passed"], 1)
            self.assertEqual(report["summary"]["m1"]["errors"], 1)
            self.assertEqual(report["summary"]["m2"]["passed"], 2)
            self.assertEqual(report["summary"]["m2"]["errors"], 0)
            self.assertIn("error", report["cases"][1]["models"]["m1"])

    def test_train_qlora_presets_model_size_and_rslora(self) -> None:
        from training.train_qlora import MODEL_PRESETS, detect_gpu_preset, resolve_training_args

        self.assertEqual(detect_gpu_preset(15.0, "Tesla T4"), "t4")
        self.assertEqual(detect_gpu_preset(22.5, "NVIDIA L4"), "l4")
        self.assertEqual(detect_gpu_preset(40.0, "NVIDIA A100-SXM4-40GB"), "a100")

        t4_args = resolve_training_args(["--mode", "sft", "--preset", "t4"])
        self.assertEqual(t4_args.max_seq_len, 3072)
        self.assertEqual(t4_args.lora_r, 32)
        self.assertTrue(t4_args.use_rslora)
        self.assertEqual(t4_args.base_model, MODEL_PRESETS["8b"])

        override_args = resolve_training_args(
            ["--mode", "sft", "--preset", "a100", "--lora-r", "16", "--model-size", "4b", "--no-rslora"]
        )
        self.assertEqual(override_args.lora_r, 16)
        self.assertEqual(override_args.batch_size, 4)
        self.assertEqual(override_args.base_model, MODEL_PRESETS["4b"])
        self.assertFalse(override_args.use_rslora)

    def test_evaluate_models_warmup_smart_tools_and_categories(self) -> None:
        events: list[str] = []
        tool_counts: list[int] = []

        class _WarmEvalClient:
            def warmup_model(self, model_name: str) -> bool:
                events.append(f"warmup:{model_name}")
                return True

            def chat(self, *, model: str, messages, tools=None, options=None, think=None):
                events.append(f"chat:{model}")
                if tools is not None:
                    tool_counts.append(len(tools))
                return LLMResponse(
                    content="Nominal.",
                    tool_calls=[{"function": {"name": "diagnostico_red", "arguments": {}}}] if tools else [],
                    eval_count=2,
                )

        cases = [
            {"id": "n1", "category": "tool_call", "prompt": "revisa los puertos en red", "expected_tool": "diagnostico_red"},
            {"id": "v1", "category": "voice", "prompt": "estado", "max_chars": 80},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            report = evaluate_models(
                cases,
                ["jasper-qwen3-vl"],
                Path(tmp) / "eval_v3.json",
                client=_WarmEvalClient(),  # type: ignore[arg-type]
                warmup=True,
                tool_selection="smart",
            )
            self.assertEqual(events, ["warmup:jasper-qwen3-vl", "chat:jasper-qwen3-vl", "chat:jasper-qwen3-vl"])
            self.assertTrue(tool_counts and tool_counts[0] < 20)
            self.assertEqual(report["summary"]["jasper-qwen3-vl"]["by_category"]["tool_call"]["passed"], 1)
            self.assertEqual(report["summary"]["jasper-qwen3-vl"]["by_category"]["voice"]["passed"], 1)
            self.assertTrue(report["options"]["warmup"])
            self.assertEqual(report["options"]["tool_selection"], "smart")

    def test_pii_redactor_preserves_tool_args_paths_and_commands(self) -> None:
        from training.pii_redactor import redact_conversation, redact_text

        # Evitar falsos positivos en parámetros técnicos y pwd=/ruta
        self.assertEqual(
            redact_text("max_tokens=1024 prompt_tokens=200 pwd=/workspace/src"),
            "max_tokens=1024 prompt_tokens=200 pwd=/workspace/src",
        )
        # Seguir redactando secretos reales (API keys, DB_PWD, tokens)
        red_sec = redact_text("DB_PWD=supersecret123 JASPER_HOME_ASSISTANT_TOKEN=abcdef123456")
        self.assertNotIn("supersecret123", red_sec)
        self.assertNotIn("abcdef123456", red_sec)

        msgs = [
            {"role": "user", "content": r"Abre C:\Users\Arturo\notes.txt y escribe a personal@gmail.com"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "gestionar_archivo",
                            "arguments": {
                                "ruta": r"C:\Users\Arturo\Projects\app.py",
                                "comando": "pwd=/workspace max_tokens=1024",
                                "secret": "sk-1234567890abcdefghijklmnop",
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "gestionar_correo",
                            "arguments": {"accion": "enviar", "para": "real.person@gmail.com"},
                        },
                    },
                ],
            },
        ]
        cleaned = redact_conversation(msgs, preserve_example_domains=False)
        # En prosa del usuario sí redacta ruta personal y correo
        self.assertIn(r"C:\Users\<USER>", cleaned[0]["content"])
        self.assertIn("[REDACTED_EMAIL]", cleaned[0]["content"])
        # En tool_calls.arguments preserva ruta y comando válidos, redacta sk-... y usa email sintético válido
        args0 = cleaned[1]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(args0["ruta"], r"C:\Users\Arturo\Projects\app.py")
        self.assertEqual(args0["comando"], "pwd=/workspace max_tokens=1024")
        self.assertNotIn("sk-1234567890", args0["secret"])
        args1 = cleaned[1]["tool_calls"][1]["function"]["arguments"]
        self.assertEqual(args1["para"], "contacto@ejemplo.local")
        self.assertNotIn("[REDACTED_EMAIL]", json.dumps(args1))

        # preserve_example_domains=True conserva dominios de ejemplo del seed
        seed_msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "gestionar_correo", "arguments": {"para": "maria@ejemplo.com"}}}
                ],
            }
        ]
        cleaned_seed = redact_conversation(seed_msgs, preserve_example_domains=True)
        self.assertEqual(
            cleaned_seed[0]["tool_calls"][0]["function"]["arguments"]["para"],
            "maria@ejemplo.com",
        )

    def test_score_case_voice_persona_and_forbid_tool_calls(self) -> None:
        voice_case = {"id": "v1", "category": "voice", "max_chars": 180}
        self.assertTrue(score_case(voice_case, "Sistemas operativos en local. CPU al 18%.", [])["passed"])
        self.assertFalse(score_case(voice_case, "```bash\nls\n```", [])["passed"])
        self.assertFalse(score_case(voice_case, "Todo listo ✅", [])["passed"])
        self.assertFalse(
            score_case(voice_case, "Uno. Dos. Tres. Cuatro frases.", [])["passed"]
        )

        persona_case = {"id": "p1", "category": "persona"}
        self.assertTrue(score_case(persona_case, "En línea. Listo para revisar el repositorio.", [])["passed"])
        self.assertFalse(score_case(persona_case, "", [])["passed"])
        self.assertFalse(score_case(persona_case, "Estoy aquí para ayudarte en todo.", [])["passed"])
        self.assertFalse(score_case(persona_case, "Sistemas activos 🚀", [])["passed"])
        self.assertFalse(score_case(persona_case, "Listo!! Procediendo!!", [])["passed"])

        clarify_case = {"id": "c1", "category": "clarification", "forbid_tool_calls": True}
        self.assertTrue(score_case(clarify_case, "Indica la ruta exacta del archivo.", [])["passed"])
        bad_call = score_case(
            clarify_case,
            "Indica la ruta exacta.",
            [{"function": {"name": "gestionar_archivo", "arguments": {}}}],
        )
        self.assertFalse(bad_call["passed"])
        self.assertFalse(bad_call["checks"]["no_unexpected_tool_call"])

    def test_evaluation_cases_24x3_coverage(self) -> None:
        from collections import defaultdict

        cases = load_cases(TRAINING_DIR / "evaluation_cases.jsonl")
        ids = [c["id"] for c in cases]
        prompts = [c["prompt"].strip().lower() for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(prompts), len(set(prompts)))

        with tempfile.TemporaryDirectory() as tmp:
            reg = build_default_registry(Path(tmp))
            valid_tools = set(reg.names())
            self.assertEqual(len(valid_tools), 24)
            counts: dict[str, int] = defaultdict(int)
            kinds: dict[str, set[str]] = defaultdict(set)
            for c in cases:
                ref = c.get("tool_ref") or c.get("expected_tool")
                if ref:
                    self.assertIn(ref, valid_tools)
                    counts[ref] += 1
                    kind = c.get("case_kind") or ("standard" if c.get("expected_tool") else "")
                    if kind:
                        kinds[ref].add(kind)
            for tool in sorted(valid_tools):
                self.assertGreaterEqual(counts[tool], 3, f"{tool} tiene menos de 3 casos")
                self.assertTrue(
                    {"standard", "ambiguous", "edge_or_safety"}.issubset(kinds[tool]),
                    f"{tool} no cubre los 3 escenarios: {kinds[tool]}",
                )


if __name__ == "__main__":
    unittest.main()
