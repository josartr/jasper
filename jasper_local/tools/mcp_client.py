"""Cliente MCP (Model Context Protocol) sobre stdio JSON-RPC 2.0 para extensibilidad local."""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any

from core.logging_utils import get_logger
from core.policy import RiskLevel
from tools.registry import ToolContext, ToolRegistry, ToolSpec

logger = get_logger("mcp")


class _MCPStdioConnection:
    """Gestiona una conexión JSON-RPC 2.0 sobre stdin/stdout de un servidor MCP local."""

    def __init__(self, name: str, command: str, args: list[str], env: dict[str, str] | None = None) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 1

    def start(self) -> None:
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self.env,
            shell=False,
        )
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "jasper-local", "version": "2.0.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin:
            return
        msg = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        with self._lock:
            self._proc.stdin.write(msg + "\n")
            self._proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError(f"Servidor MCP '{self.name}' no está iniciado.")
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Servidor MCP '{self.name}' cerró la conexión.")
                line = line.strip()
                if not line:
                    continue
                try:
                    resp = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if resp.get("id") == req_id:
                    if "error" in resp:
                        raise RuntimeError(f"MCP error ({self.name}): {resp['error']}")
                    return resp.get("result") or {}

    def list_tools(self) -> list[dict[str, Any]]:
        result = self.request("tools/list", {})
        tools = result.get("tools") or []
        return [t for t in tools if isinstance(t, dict) and t.get("name")]

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        result = self.request("tools/call", {"name": tool_name, "arguments": arguments})
        content = result.get("content") or []
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            return "\n".join(parts)
        return json.dumps(result, ensure_ascii=False)

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=3)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None


class MCPClientManager:
    """Lee mcp_servers.json, conecta servidores stdio habilitados y registra sus tools."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = Path(config_path)
        self._connections: dict[str, _MCPStdioConnection] = {}
        self._registered_tools: list[str] = []

    def load_and_register(self, registry: ToolRegistry) -> int:
        if not self.config_path.is_file():
            return 0
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("No se pudo leer %s: %s", self.config_path, exc)
            return 0

        servers = data.get("servers") or data.get("mcpServers") or {}
        if not isinstance(servers, dict):
            return 0

        count = 0
        for name, cfg in servers.items():
            if not isinstance(cfg, dict) or not cfg.get("enabled", True):
                continue
            command = str(cfg.get("command") or "").strip()
            args = [str(a) for a in (cfg.get("args") or [])]
            if not command:
                continue
            conn = _MCPStdioConnection(name=name, command=command, args=args)
            try:
                conn.start()
                tools = conn.list_tools()
                self._connections[name] = conn
                for t in tools:
                    orig_name = str(t["name"])
                    full_name = f"mcp__{name}__{orig_name}"
                    schema = t.get("inputSchema") or {"type": "object", "properties": {}}

                    def _make_handler(c: _MCPStdioConnection, tname: str, fname: str):
                        def _handler(targs: dict[str, Any], ctx: ToolContext) -> str:
                            def _exec() -> str:
                                return c.call_tool(tname, targs)

                            allowed, msg, req = ctx.policy.require_confirmation(
                                session_id=ctx.session_id,
                                tool_name=fname,
                                action_label=f"Invocar MCP {fname}",
                                target_path=c.name,
                                risk_summary=f"Llamada a herramienta externa MCP '{tname}' en servidor '{c.name}'.",
                                risk_enum=RiskLevel.SYSTEM_ACTION,
                                args=targs,
                                execute_fn=_exec,
                            )
                            if not allowed and req is not None and req.status == "pending":
                                ctx.pending_confirmation = req
                            return msg

                        return _handler

                    registry.register(
                        ToolSpec(
                            name=full_name,
                            description=f"[MCP:{name}] {t.get('description') or orig_name}",
                            parameters=schema,
                            handler=_make_handler(conn, orig_name, full_name),
                            risk_level=RiskLevel.SYSTEM_ACTION,
                            source=f"mcp:{name}",
                        )
                    )
                    self._registered_tools.append(full_name)
                    count += 1
            except Exception as exc:
                logger.warning("Fallo iniciando servidor MCP '%s': %s", name, exc)
                conn.stop()
        return count

    def shutdown(self) -> None:
        for conn in self._connections.values():
            conn.stop()
        self._connections.clear()
        self._registered_tools.clear()
