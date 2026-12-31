"""
Constructor y validador de dataset QLoRA para J.A.S.P.E.R.
Combina training/seed_dataset.jsonl + turnos aprobados de training/raw_logs.jsonl
y genera training/dataset_final.jsonl listo para SFT (ChatML / tool_calls).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_SEED = TRAINING_DIR / "seed_dataset.jsonl"
DEFAULT_RAW = TRAINING_DIR / "raw_logs.jsonl"
DEFAULT_OUTPUT = TRAINING_DIR / "dataset_final.jsonl"

VALID_ROLES = {"system", "user", "assistant", "tool"}

MULETILLAS_PROHIBIDAS = (
    "¡hola!",
    "¡claro que sí!",
    "por supuesto",
    "con mucho gusto",
    "¿en qué más te puedo ayudar?",
    "como modelo de lenguaje",
)


def _cargar_jsonl(ruta: Path) -> list[dict[str, Any]]:
    if not ruta.exists():
        return []
    registros: list[dict[str, Any]] = []
    with ruta.open("r", encoding="utf-8") as fh:
        for num, linea in enumerate(fh, start=1):
            linea = linea.strip()
            if not linea:
                continue
            try:
                obj = json.loads(linea)
                if isinstance(obj, dict):
                    registros.append(obj)
            except json.JSONDecodeError as exc:
                print(f"[AVISO] Línea {num} inválida en {ruta.name}: {exc}")
    return registros


def _serializar_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    limpios: list[dict[str, Any]] = []
    if not isinstance(tool_calls, list):
        return limpios
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function", {})
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        limpios.append(
            {
                "type": "function",
                "function": {
                    "name": str(fn["name"]),
                    "arguments": args if isinstance(args, dict) else {},
                },
            }
        )
    return limpios


def _normalizar_conversacion(registro: dict[str, Any]) -> dict[str, Any] | None:
    mensajes_raw = registro.get("messages")
    if not isinstance(mensajes_raw, list) or len(mensajes_raw) < 2:
        return None

    normalizados: list[dict[str, Any]] = []
    tiene_usuario = False
    tiene_asistente_final = False

    for msg in mensajes_raw:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        if role not in VALID_ROLES:
            continue

        content = str(msg.get("content", "") or "").strip()
        tool_calls = _serializar_tool_calls(msg.get("tool_calls"))

        if role == "assistant":
            # Filtra respuestas contaminadas con muletillas genéricas de chatbot
            lower = content.lower()
            if any(m in lower for m in MULETILLAS_PROHIBIDAS):
                return None
            if content:
                tiene_asistente_final = True

        if role == "user" and content:
            tiene_usuario = True

        item: dict[str, Any] = {"role": role, "content": content}
        if tool_calls:
            item["tool_calls"] = tool_calls
        if role == "tool" and msg.get("tool_name"):
            item["name"] = str(msg["tool_name"])
        elif role == "tool" and msg.get("name"):
            item["name"] = str(msg["name"])

        if not content and not tool_calls:
            continue
        normalizados.append(item)

    if not (tiene_usuario and tiene_asistente_final):
        return None

    return {"messages": normalizados}


def construir_dataset(
    seed_path: Path = DEFAULT_SEED,
    raw_path: Path = DEFAULT_RAW,
    output_path: Path = DEFAULT_OUTPUT,
    incluir_no_aprobados: bool = False,
) -> dict[str, int]:
    seed_items = _cargar_jsonl(seed_path)
    raw_items = _cargar_jsonl(raw_path)

    filtrados_raw = [
        item
        for item in raw_items
        if (incluir_no_aprobados or item.get("approved") is True)
        and not item.get("has_image", False)
    ]
    omitidos_sin_revision = sum(
        1
        for item in raw_items
        if item.get("approved") is not True
    )
    omitidos_con_imagen = sum(1 for item in raw_items if item.get("has_image", False))

    vistos: set[str] = set()
    finales: list[dict[str, Any]] = []
    descartados = 0

    for origen in [*seed_items, *filtrados_raw]:
        norm = _normalizar_conversacion(origen)
        if norm is None:
            descartados += 1
            continue
        huella = hashlib.sha256(
            json.dumps(norm, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if huella in vistos:
            continue
        vistos.add(huella)
        finales.append(norm)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for ejemplo in finales:
            fh.write(json.dumps(ejemplo, ensure_ascii=False) + "\n")

    con_tools = sum(
        1
        for ej in finales
        if any("tool_calls" in m for m in ej["messages"])
    )

    return {
        "seed_leidos": len(seed_items),
        "raw_leidos": len(filtrados_raw),
        "raw_pendientes_revision": omitidos_sin_revision,
        "raw_con_imagen_omitidos": omitidos_con_imagen,
        "descartados": descartados,
        "total_final": len(finales),
        "con_tool_calls": con_tools,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construye dataset_final.jsonl para QLoRA de J.A.S.P.E.R."
    )
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--all-raw",
        action="store_true",
        help="Incluye logs no aprobados; úsalo solo tras revisión manual de privacidad y calidad.",
    )
    args = parser.parse_args()

    stats = construir_dataset(
        seed_path=args.seed,
        raw_path=args.raw,
        output_path=args.output,
        incluir_no_aprobados=args.all_raw,
    )
    print("Dataset QLoRA compilado correctamente:")
    print(f"  - Ejemplos semilla : {stats['seed_leidos']}")
    print(f"  - Logs reales      : {stats['raw_leidos']}")
    print(f"  - Pendientes de revisión: {stats['raw_pendientes_revision']}")
    print(f"  - Ejemplos con imagen omitidos: {stats['raw_con_imagen_omitidos']}")
    print(f"  - Descartados      : {stats['descartados']}")
    print(f"  - Total único      : {stats['total_final']} ({stats['con_tool_calls']} con tool_calls)")
    print(f"  - Salida           : {args.output}")


if __name__ == "__main__":
    main()
