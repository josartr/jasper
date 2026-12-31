import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Iterator

from api.server import create_app
from config import JasperConfig
from core.brain import JasperBrain
from core.memory import JasperMemory
from core.llm_client import StreamChunk


class _FakeLLM:
    def list_models(self, timeout: float = 2.0) -> list[dict[str, Any]]:
        return [{"name": "jasper-qwen3-vl", "sizeGb": 5.0}]

    def embed(self, text: str, model: str = "") -> list[float] | None:
        return None

    def chat_stream(self, **kwargs: Any) -> Iterator[StreamChunk]:
        yield StreamChunk(content="Sistemas ", done=False)
        yield StreamChunk(content="nominales.", done=True, eval_count=4)


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    query: str = "",
) -> tuple[int, bytes, dict[str, str]]:
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    req_headers = [(b"host", b"127.0.0.1:8765")]
    if body is not None:
        req_headers.append((b"content-type", b"application/json"))
    for k, v in (headers or {}).items():
        req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": query.encode("latin-1"),
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8765),
    }

    sent = False
    done_event = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers") or []:
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body") or b"")
            if not message.get("more_body", False):
                done_event.set()

    await app(scope, receive, send)
    done_event.set()
    return status_code, b"".join(chunks), resp_headers


class ApiTests(unittest.TestCase):
    def test_core_endpoints_and_sse_streaming_and_token_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = JasperConfig(
                db_path=root / "m.db",
                raw_logs_path=root / "raw.jsonl",
                workspace_dir=root / "ws",
                api_token="secret-local-token",
                proactive_enabled=False,
            )
            mem = JasperMemory(cfg.db_path)
            brain = JasperBrain(memory=mem, config=cfg, llm_client=_FakeLLM())
            app = create_app(config=cfg, memory=mem, brain=brain, start_background_daemon=False)
            auth = {"X-Jasper-Token": "secret-local-token"}

            try:
                # Health público
                st, raw, _ = asyncio.run(_asgi_request(app, "GET", "/api/health"))
                self.assertEqual(st, 200)
                health = json.loads(raw)
                self.assertTrue(health["llmOnline"])
                self.assertEqual(health["llmUrl"], cfg.llm_url)
                self.assertTrue(health["authRequired"])
                self.assertEqual(health["toolSelectionMode"], "smart")
                self.assertFalse(health["thinkByDefault"])

                # Endpoint protegido sin token -> 401
                st, _, _ = asyncio.run(_asgi_request(app, "GET", "/api/telemetry"))
                self.assertEqual(st, 401)

                # Con token -> 200
                st, raw, _ = asyncio.run(_asgi_request(app, "GET", "/api/telemetry", headers=auth))
                self.assertEqual(st, 200)
                self.assertIn("cpu", json.loads(raw))

                # Memoria CRUD
                st, raw, _ = asyncio.run(
                    _asgi_request(
                        app,
                        "POST",
                        "/api/memory",
                        body={"category": "proyecto", "key": "k1", "content": "Prueba memoria"},
                        headers=auth,
                    )
                )
                self.assertEqual(st, 200)
                fact_id = json.loads(raw)["id"]

                st, raw, _ = asyncio.run(
                    _asgi_request(app, "GET", "/api/memory", query="q=Prueba", headers=auth)
                )
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw)["facts"][0]["id"], fact_id)

                # Streaming SSE con think=True
                st, raw, hdrs = asyncio.run(
                    _asgi_request(
                        app,
                        "POST",
                        "/api/chat/stream",
                        body={"session_id": "web-1", "prompt": "Estado", "think": True},
                        headers=auth,
                    )
                )
                self.assertEqual(st, 200)
                self.assertIn("text/event-stream", hdrs.get("content-type", ""))
                text = raw.decode("utf-8")
                self.assertIn('"think": true', text)
                self.assertIn('"type": "token"', text)
                self.assertIn("Sistemas ", text)
                self.assertIn('"type": "done"', text)

                # Descarga ZIP
                st, raw, hdrs = asyncio.run(_asgi_request(app, "GET", "/api/project/zip", headers=auth))
                self.assertEqual(st, 200)
                self.assertEqual(raw[:2], b"PK")

                # Tools list
                st, raw, _ = asyncio.run(_asgi_request(app, "GET", "/api/tools", headers=auth))
                self.assertEqual(st, 200)
                self.assertGreaterEqual(len(json.loads(raw)["tools"]), 12)
            finally:
                mem.cerrar()


if __name__ == "__main__":
    unittest.main()
