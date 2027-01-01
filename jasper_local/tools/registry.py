"""Registro extensible de herramientas locales y MCP con esquemas OpenAI-compatible (llama.cpp)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable

from core.policy import ConfirmationRequest, RiskLevel

_CORE_TOOLS: tuple[str, ...] = (
    "estado_sistema",
    "gestionar_archivo",
    "buscar_memoria",
    "guardar_memoria",
)

_TOOL_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        (
            "proceso", "procesos", "pid", "matar", "cerrar", "abrir", "programa",
            "app", "aplicacion", "vscode", "code", "chrome", "navegador", "terminal",
            "calculadora", "notepad", "portapapeles", "clipboard", "copia", "pega",
            "ventana", "activa", "ram", "cpu", "memoria", "disco", "sistema", "lento",
        ),
        ("inspeccionar_procesos", "abrir_programa", "cerrar_programa", "portapapeles", "ventana_activa"),
    ),
    (
        (
            "codigo", "archivo", "script", "python", "py", "cpp", "ts", "js", "json",
            "yaml", "parche", "parchear", "edita", "editar", "corrige", "corregir",
            "busca", "buscar", "grep", "sintaxis", "error", "bug", "log", "build",
            "compila", "compilar", "ejecuta", "ejecutar", "test", "prueba", "workspace",
            "proyecto", "arquitectura", "donde", "funcion", "clase", "modulo", "readme", "config",
        ),
        ("parchear_archivo", "buscar_en_codigo", "consultar_proyecto", "analizar_sintaxis", "ejecutar_python"),
    ),
    (
        (
            "red", "network", "puerto", "puertos", "port", "ports", "dns", "conexion",
            "conectividad", "localhost", "ip", "internet", "socket", "ping", "latencia",
            "llama", "llm", "servidor",
        ),
        ("diagnostico_red",),
    ),
    (
        (
            "git", "commit", "diff", "rama", "branch", "status", "repo", "repositorio",
            "comando", "shell", "pytest", "npm", "node", "llama", "ls", "dir", "whoami",
        ),
        ("gestionar_git", "ejecutar_comando"),
    ),
    (
        (
            "recuerda", "recordar", "recordatorio", "recordatorios", "alarma", "avisa",
            "avisar", "agenda", "programa", "programar", "mañana", "minuto", "minutos",
            "hora", "horas", "pendiente", "pendientes", "completar",
        ),
        ("gestionar_recordatorio",),
    ),
    (
        (
            "pantalla", "captura", "capturar", "imagen", "foto", "mira", "ver",
            "monitor", "visual", "click", "clic", "doble", "raton", "mouse", "cursor",
            "escribe", "escribir", "tecla", "atajo", "ctrl", "alt", "enter", "gui",
        ),
        ("capturar_pantalla", "accion_gui"),
    ),
    (
        (
            "correo", "correos", "email", "emails", "mail", "mails", "bandeja", "inbox",
            "gmail", "outlook", "factura", "facturas", "boleta", "remitente", "asunto",
            "envia", "enviar", "leidos", "buzon", "borrador", "borradores", "draft",
            "redacta", "redactar",
        ),
        ("gestionar_correo",),
    ),
    (
        (
            "tarea", "tareas", "lista", "listas", "compras", "supermercado", "pendiente",
            "pendientes", "agenda", "calendario", "evento", "eventos", "reunion",
            "reuniones", "cita", "citas", "hoy", "semana", "manana", "horario", "dia", "rutina",
        ),
        ("gestionar_tareas", "gestionar_agenda", "gestionar_recordatorio"),
    ),
    (
        (
            "hogar", "casa", "luz", "luces", "lampara", "enchufe", "termostato", "clima",
            "calefaccion", "aire", "ventilador", "persiana", "cerradura", "alarma", "escena",
            "domotica", "dispositivo", "dispositivos", "home", "assistant", "sensor",
            "sensores", "temperatura", "encender", "enciende", "apagar", "apaga", "living",
            "salon", "cocina", "dormitorio", "oficina", "puerta",
        ),
        ("controlar_hogar",),
    ),
)


def _normalize_text(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def _shorten_description(text: str, max_len: int = 90) -> str:
    first_line = " ".join((text or "").splitlines()).strip()
    if len(first_line) <= max_len:
        return first_line
    cut = first_line[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,.;:")
    return (cut or first_line[: max_len - 1]) + "…"


def _compact_parameters(params: dict[str, Any]) -> dict[str, Any]:
    raw_props = params.get("properties")
    if not isinstance(raw_props, dict):
        return {"type": params.get("type", "object"), "properties": {}, "required": list(params.get("required") or [])}
    compact_props: dict[str, Any] = {}
    for prop_name, prop_def in raw_props.items():
        if not isinstance(prop_def, dict):
            compact_props[prop_name] = prop_def
            continue
        slim: dict[str, Any] = {}
        for key in ("type", "enum", "items"):
            if key in prop_def:
                slim[key] = prop_def[key]
        compact_props[prop_name] = slim
    return {
        "type": params.get("type", "object"),
        "properties": compact_props,
        "required": list(params.get("required") or []),
    }


@dataclass
class ToolContext:
    """Contexto inyectado en cada invocación de herramienta."""

    session_id: str
    policy: Any  # PolicyEngine
    memory: Any = None  # JasperMemory
    llm_client: Any = None  # LLMClient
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

    def to_llm_schema(self, compact: bool = False) -> dict[str, Any]:
        params = dict(self.parameters) if self.parameters else {"type": "object", "properties": {}}
        if "type" not in params:
            params["type"] = "object"
        if "properties" not in params:
            params["properties"] = {}
        if self.required and "required" not in params:
            params["required"] = list(self.required)
        elif "required" not in params:
            params["required"] = []

        description = _shorten_description(self.description, 90) if compact else self.description
        if compact:
            params = _compact_parameters(params)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": description,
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
    """Almacena herramientas nativas y MCP y exporta sus esquemas para llama.cpp y QLoRA."""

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

    def to_llm_tools(self, compact: bool = False) -> list[dict[str, Any]]:
        return [spec.to_llm_schema(compact=compact) for spec in self.all_specs()]

    def select_tools_for_query(
        self,
        query: str,
        mode: str = "smart",
        has_image: bool = False,
        compact: bool = True,
    ) -> list[dict[str, Any]]:
        """Selecciona el subconjunto óptimo de herramientas para reducir tokens de prefill."""
        if (mode or "smart").strip().lower() == "all":
            return self.to_llm_tools(compact=compact)

        selected: set[str] = {name for name in _CORE_TOOLS if name in self._tools}
        # Incluir siempre herramientas MCP externas registradas por el usuario.
        for name, spec in self._tools.items():
            if spec.source.startswith("mcp:"):
                selected.add(name)

        norm_q = _normalize_text(query)
        tokens = set(norm_q.replace("/", " ").replace(".", " ").replace("-", " ").split())
        for keywords, tool_names in _TOOL_GROUPS:
            if any(kw in tokens or (len(kw) >= 5 and kw in norm_q) for kw in keywords):
                for tname in tool_names:
                    if tname in self._tools:
                        selected.add(tname)

        if has_image:
            for tname in ("capturar_pantalla", "accion_gui"):
                if tname in self._tools:
                    selected.add(tname)

        return [
            self._tools[name].to_llm_schema(compact=compact)
            for name in sorted(selected)
        ]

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
