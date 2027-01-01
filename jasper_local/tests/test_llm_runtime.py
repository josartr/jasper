import io
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from config import JasperConfig
from core.llama_runtime import LlamaServerManager, discover_gguf_pair
from core.llm_client import (
    LLMClient,
    _convert_messages_to_openai,
    _parse_xml_tool_calls,
    _validate_localhost_url,
)


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, lines: list[bytes]) -> None:
        super().__init__(b"".join(lines))
        self.status = 200

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class LLMRuntimeTests(unittest.TestCase):
    def test_validate_localhost_url(self) -> None:
        self.assertEqual(_validate_localhost_url("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080")
        self.assertEqual(_validate_localhost_url("http://localhost:8080/"), "http://localhost:8080")
        self.assertEqual(_validate_localhost_url("http://[::1]:8080/v1/"), "http://[::1]:8080")
        with self.assertRaises(ValueError):
            _validate_localhost_url("https://api.openai.com/v1")
        with self.assertRaises(ValueError):
            _validate_localhost_url("http://127.0.0.1:8080/custom")

    def test_convert_messages_multimodal_and_tool_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "frame.png"
            img.write_bytes(b"PNGDATA")
            msgs = [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "Analiza", "images": [str(img)]},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "estado_sistema", "arguments": {"detalle": True}}}],
                },
                {"role": "tool", "tool_name": "estado_sistema", "content": "CPU 12%"},
            ]
            out = _convert_messages_to_openai(msgs)
            self.assertEqual(out[1]["role"], "user")
            self.assertIsInstance(out[1]["content"], list)
            self.assertEqual(out[1]["content"][0], {"type": "text", "text": "Analiza"})
            self.assertTrue(out[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

            call_id = out[2]["tool_calls"][0]["id"]
            self.assertEqual(json.loads(out[2]["tool_calls"][0]["function"]["arguments"]), {"detalle": True})
            self.assertEqual(out[3]["tool_call_id"], call_id)
            self.assertEqual(out[3]["name"], "estado_sistema")

    def test_sse_chat_stream_fragmented_tool_calls_thinking_and_usage(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning_content":"plan "},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"<thi"},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"nk>interno</think>Listo."},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_42","function":{"name":"estado_","arguments":"{\\"a\\":"}}]},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"sistema","arguments":"1}"}}]},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":18}}\n\n',
            b"data: [DONE]\n\n",
        ]
        cli = LLMClient(base_url="http://127.0.0.1:8080", max_retries=0)
        with mock.patch.object(cli, "_open_json", return_value=_FakeHTTPResponse(sse_lines)):
            resp = cli.chat(
                model="jasper-qwen3-vl",
                messages=[{"role": "user", "content": "Estado"}],
                think=False,
            )
        self.assertEqual(resp.content, "Listo.")
        self.assertIn("plan ", resp.thinking)
        self.assertIn("interno", resp.thinking)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0]["id"], "call_42")
        self.assertEqual(resp.tool_calls[0]["function"]["name"], "estado_sistema")
        self.assertEqual(resp.tool_calls[0]["function"]["arguments"], {"a": 1})
        self.assertEqual(resp.prompt_eval_count, 120)
        self.assertEqual(resp.eval_count, 18)

    def test_sse_chat_stream_timings_fallback(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"Hola."},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"prompt_n":88,"predicted_n":14}}\n\n',
            b"data: [DONE]\n\n",
        ]
        cli = LLMClient(base_url="http://127.0.0.1:8080", max_retries=0)
        with mock.patch.object(cli, "_open_json", return_value=_FakeHTTPResponse(sse_lines)):
            resp = cli.chat(
                model="jasper-qwen3-vl",
                messages=[{"role": "user", "content": "Hola"}],
                think=False,
            )
        self.assertEqual(resp.content, "Hola.")
        self.assertEqual(resp.prompt_eval_count, 88)
        self.assertEqual(resp.eval_count, 14)

    def test_chat_stream_forwards_sampling_penalties(self) -> None:
        captured: dict[str, object] = {}

        def _fake_open(method, path, payload=None, timeout=None):
            captured["method"] = method
            captured["path"] = path
            captured["payload"] = payload
            return _FakeHTTPResponse(
                [
                    b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
            )

        cli = LLMClient(base_url="http://127.0.0.1:8080", max_retries=0)
        with mock.patch.object(cli, "_open_json", side_effect=_fake_open):
            cli.chat(
                model="jasper-qwen3-vl",
                messages=[{"role": "user", "content": "hola"}],
                options={
                    "temperature": 0.25,
                    "top_p": 0.85,
                    "top_k": 20,
                    "repeat_penalty": 1.15,
                    "presence_penalty": 0.6,
                    "frequency_penalty": 0.2,
                },
                think=False,
            )
        payload = captured["payload"]
        assert isinstance(payload, dict)
        self.assertEqual(payload["top_p"], 0.85)
        self.assertEqual(payload["top_k"], 20)
        self.assertEqual(payload["repeat_penalty"], 1.15)
        self.assertEqual(payload["presence_penalty"], 0.6)
        self.assertEqual(payload["frequency_penalty"], 0.2)

    def test_parse_xml_tool_calls_fallback(self) -> None:
        raw = 'Revisando.\n<tool_call>\n{"name": "estado_sistema", "arguments": {"corto": true}}\n</tool_call>'
        cleaned, calls = _parse_xml_tool_calls(raw)
        self.assertEqual(cleaned, "Revisando.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "estado_sistema")
        self.assertEqual(calls[0]["function"]["arguments"], {"corto": True})

    def test_post_timeout_does_not_retry(self) -> None:
        cli = LLMClient(base_url="http://127.0.0.1:8080", max_retries=3)
        with mock.patch.object(urllib.request, "urlopen", side_effect=TimeoutError("timed out")) as mocked:
            with self.assertRaises(RuntimeError):
                cli._open_json("POST", "/v1/chat/completions", payload={"model": "x"})
            self.assertEqual(mocked.call_count, 1)

    def test_discover_gguf_pair_and_build_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            (models / "mmproj-qwen3-f16.gguf").write_bytes(b"mm")
            (models / "other-7b.gguf").write_bytes(b"o")
            (models / "jasper-qwen3-vl-q4_k_m.gguf").write_bytes(b"j")

            model_path, mmproj_path = discover_gguf_pair(models)
            assert model_path is not None and mmproj_path is not None
            self.assertEqual(model_path.name, "jasper-qwen3-vl-q4_k_m.gguf")
            self.assertEqual(mmproj_path.name, "mmproj-qwen3-f16.gguf")

            cfg = JasperConfig(
                models_dir=models,
                llm_url="http://127.0.0.1:8080",
                num_ctx=8192,
                n_gpu_layers=20,
                llm_threads=6,
            )
            mgr = LlamaServerManager(cfg, base_dir=Path(tmp))
            cmd = mgr.build_command(Path(tmp) / "llama-server", model_path, mmproj_path=mmproj_path)
            self.assertIn("--model", cmd)
            self.assertIn(str(model_path), cmd)
            self.assertIn("--alias", cmd)
            self.assertIn("jasper-qwen3-vl", cmd)
            self.assertIn("--jinja", cmd)
            self.assertIn("--ctx-size", cmd)
            self.assertIn("8192", cmd)
            self.assertIn("--mmproj", cmd)
            self.assertIn(str(mmproj_path), cmd)
            self.assertIn("--n-gpu-layers", cmd)
            self.assertIn("20", cmd)
            self.assertIn("--threads", cmd)
            self.assertIn("6", cmd)
            self.assertIn("--threads-batch", cmd)
            self.assertIn("--parallel", cmd)
            self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")
            self.assertNotIn("--cache-reuse", cmd)

            cmd_text_only = mgr.build_command(Path(tmp) / "llama-server", model_path, mmproj_path=None)
            self.assertIn("--cache-reuse", cmd_text_only)
            self.assertIn("256", cmd_text_only)

            cfg_auto = JasperConfig(
                models_dir=models,
                llm_url="http://127.0.0.1:8080",
                num_ctx=8192,
                llm_threads=0,
            )
            mgr_auto = LlamaServerManager(cfg_auto, base_dir=Path(tmp))
            cmd_auto = mgr_auto.build_command(Path(tmp) / "llama-server", model_path, mmproj_path=mmproj_path)
            t_gen = int(cmd_auto[cmd_auto.index("--threads") + 1])
            t_batch = int(cmd_auto[cmd_auto.index("--threads-batch") + 1])
            self.assertGreater(t_gen, 0)
            self.assertLessEqual(t_gen, t_batch)
            self.assertNotIn("--cache-reuse", cmd_auto)

    def test_find_compatible_release_and_cudart_selection(self) -> None:
        from setup_runtime import _find_compatible_release, _select_cudart_asset

        releases = [
            {
                "tag_name": "v1.3.0",
                "draft": False,
                "prerelease": False,
                "assets": [{"name": "nightly-tag.txt"}],
            },
            {
                "tag_name": "b13876",
                "draft": False,
                "prerelease": True,
                "assets": [
                    {"name": "llama-b13876-bin-win-cpu-x64.zip"},
                    {"name": "llama-b13876-bin-win-cpu-arm64.zip"},
                    {"name": "llama-b13876-bin-win-cuda-12.4-x64.zip"},
                    {"name": "llama-b13876-bin-win-cuda-13.5-x64.zip"},
                    {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip"},
                    {"name": "llama-b13876-bin-win-vulkan-x64.zip"},
                    {"name": "llama-b13876-bin-win-openvino-2026.5.1-x64.zip"},
                    {"name": "llama-b13876-bin-ubuntu-x64.tar.gz"},
                    {"name": "llama-b13876-bin-ubuntu-openvino-2026.5.1-x64.tar.gz"},
                    {"name": "llama-b13876-bin-macos-arm64.tar.gz"},
                ],
            },
        ]

        match_win_cpu = _find_compatible_release(releases, "cpu", system="windows", machine="AMD64")
        assert match_win_cpu is not None
        self.assertEqual(match_win_cpu[0]["tag_name"], "b13876")
        self.assertEqual(match_win_cpu[1]["name"], "llama-b13876-bin-win-cpu-x64.zip")

        match_win_cuda = _find_compatible_release(releases, "cuda", system="windows", machine="AMD64")
        assert match_win_cuda is not None
        self.assertEqual(match_win_cuda[1]["name"], "llama-b13876-bin-win-cuda-12.4-x64.zip")
        cudart = _select_cudart_asset(match_win_cuda[0]["assets"], match_win_cuda[1]["name"])
        assert cudart is not None
        self.assertEqual(cudart["name"], "cudart-llama-bin-win-cuda-12.4-x64.zip")

        match_win_vulkan = _find_compatible_release(releases, "vulkan", system="windows", machine="AMD64")
        assert match_win_vulkan is not None
        self.assertEqual(match_win_vulkan[1]["name"], "llama-b13876-bin-win-vulkan-x64.zip")

        match_linux_cpu = _find_compatible_release(releases, "cpu", system="linux", machine="x86_64")
        assert match_linux_cpu is not None
        self.assertEqual(match_linux_cpu[1]["name"], "llama-b13876-bin-ubuntu-x64.tar.gz")

        match_mac_metal = _find_compatible_release(releases, "metal", system="darwin", machine="arm64")
        assert match_mac_metal is not None
        self.assertEqual(match_mac_metal[1]["name"], "llama-b13876-bin-macos-arm64.tar.gz")

    def test_remote_llm_client_sends_bearer_and_manager_skips_local_spawn(self) -> None:
        captured: dict[str, str] = {}

        def _fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization") or ""
            captured["ua"] = req.get_header("User-agent") or ""
            return _FakeHTTPResponse([b'{"data":[{"id":"jasper-qwen3-vl"}]}'])

        cli = LLMClient(
            base_url="https://demo.trycloudflare.com/v1",
            allow_remote=True,
            api_key="sk-test",
            max_retries=0,
        )
        self.assertEqual(cli.base_url, "https://demo.trycloudflare.com")
        with mock.patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen):
            models = cli.list_models()
        self.assertEqual(models[0]["name"], "jasper-qwen3-vl")
        self.assertEqual(captured["auth"], "Bearer sk-test")
        self.assertIn("JASPER", captured["ua"])

        cfg = JasperConfig(
            llm_url="https://demo.trycloudflare.com",
            allow_remote_llm=True,
            llm_api_key="sk-test",
        )
        mgr = LlamaServerManager(cfg)
        with (
            mock.patch.object(mgr, "is_endpoint_reachable", return_value=True) as mocked_reach,
            mock.patch("core.llama_runtime.subprocess.Popen") as mocked_popen,
        ):
            ok, msg = mgr.ensure_started()
        self.assertTrue(ok)
        self.assertIn("remoto", msg.lower())
        mocked_reach.assert_called_once()
        mocked_popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
