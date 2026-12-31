"""Registro extensible de herramientas locales y MCP con esquemas OpenAI/Ollama."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from core.policy import ConfirmationRequest, RiskLevel


@dataclass
class ToolContext:
    """Contexto inyectado en cada invocación de herramienta."""

    session_id: str
    policy: Any  # PolicyEngine
    memory: Any = None  # JasperMemory
    ollama_client: Any = None  # OllamaClient
    config: Any = None  # JasperConfig
    pending_confirmation: ConfirmationRequest | None = None
    captured_image: dict[str, Any] | None = None


@dataclass
class ToolSpec:
    """Definición formal de una herramienta ejecutable por J.A.S.P.E.R."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], str]
    risk_level: RiskLevel = RiskLevel.READ_ONLY
    source: str = "builtin"
    required: list[str] = field(default_factory=list)

    def to_ollama_schema(self) -> dict[str, Any]:
        params = dict(self.parameters) if self.parameters else {"type": "object", "properties": {}}
        if "type" not in params:
            params["type"] = "object"
        if "properties" not in params:
            params["properties"] = {}
        if self.required and "required" not in params:
            params["required"] = list(self.required)
        elif "required" not in params:
            params["required"] = []
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": params,
            },
        }

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(args, dict):
            return False, f"Argumentos inválidos para '{self.name}': se esperaba un objeto JSON."
        req = self.required or list(self.parameters.get("required") or [])
        missing = [k for k in req if k not in args or args[k] is None]
        if missing:
            return False, f"Faltan parámetros requeridos para '{self.name}': {', '.join(missing)}."
        return True, ""


class ToolRegistry:
    """Almacena herramientas nativas y MCP y exporta sus esquemas para Ollama y QLoRA."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def all_specs(self) -> list[ToolSpec]:
        return [self._tools[k] for k in sorted(self._tools.keys())]

    def to_ollama_tools(self) -> list[dict[str, Any]]:
        return [spec.to_ollama_schema() for spec in self.all_specs()]

    def list_metadata(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "riskLevel": spec.risk_level.value,
                "source": spec.source,
                "parameters": spec.parameters,
            }
            for spec in self.all_specs()
        ]
