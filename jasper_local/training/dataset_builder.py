"""
Constructor, validador y curador de datasets QLoRA / DPO / Vision para J.A.S.P.E.R. v2.

Genera:
  - training/dataset_final.jsonl  (SFT completo deduplicado)
  - training/dataset_train.jsonl  (split estratificado 85% train)
  - training/dataset_val.jsonl    (split estratificado 15% val)
  - training/dpo_dataset.jsonl    (pares DPO seed + turnos rechazados con corrección)
  - training/vision_dataset.jsonl (solo si existen registros aprobados con imagen en disco)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
BASE_DIR = TRAINING_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.pii_redactor import redact_obj

DEFAULT_SEED = TRAINING_DIR / "seed_dataset.jsonl"
DEFAULT_DPO_SEED = TRAINING_DIR / "dpo_seed.jsonl"
DEFAULT_RAW = TRAINING_DIR / "raw_logs.jsonl"
DEFAULT_OUTPUT = TRAINING_DIR / "dataset_final.jsonl"
DEFAULT_TRAIN = TRAINING_DIR / "dataset_train.jsonl"
DEFAULT_VAL = TRAINING_DIR / "dataset_val.jsonl"
DEFAULT_DPO_OUT = TRAINING_DIR / "dpo_dataset.jsonl"
DEFAULT_VISION_OUT = TRAINING_DIR / "vision_dataset.jsonl"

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


def _escribir_jsonl(ruta: Path, items: list[dict[str, Any]]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8") as fh:
        for ejemplo in items:
            fh.write(json.dumps(ejemplo, ensure_ascii=False) + "\n")


def _get_valid_tool_names() -> set[str]:
    try:
        import tempfile

        from tools import build_default_registry

        with tempfile.TemporaryDirectory() as tmp:
            return set(build_default_registry(Path(tmp)).names())
    except Exception:
        return set()


def _serializar_tool_calls(tool_calls: Any, valid_tools: set[str] | None = None) -> tuple[list[dict[str, Any]], bool]:
    limpios: list[dict[str, Any]] = []
    if not isinstance(tool_calls, list):
        return limpios, True
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function", {})
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        name = str(fn["name"])
        if valid_tools and name not in valid_tools:
            return [], False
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
                    "name": name,
                    "arguments": args if isinstance(args, dict) else {},
                },
            }
        )
    return limpios, True


def _normalizar_conversacion(
    registro: dict[str, Any],
    valid_tools: set[str] | None = None,
    apply_pii_redaction: bool = True,
) -> dict[str, Any] | None:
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
        tool_calls, ok_tools = _serializar_tool_calls(msg.get("tool_calls"), valid_tools=valid_tools)
        if not ok_tools:
            return None

        if role == "assistant":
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

    if apply_pii_redaction:
        normalizados = redact_obj(normalizados)

    return {"messages": normalizados}


def _stratified_split(
    items: list[dict[str, Any]], val_ratio: float = 0.15, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(items) < 4 or val_ratio <= 0.0:
        return list(items), []
    buckets: dict[str, list[dict[str, Any]]] = {"tool_voice": [], "tool_text": [], "voice": [], "text": []}
    for ej in items:
        msgs = ej["messages"]
        has_tool = any("tool_calls" in m for m in msgs)
        is_voice = any(m["role"] == "user" and "[MODO VOZ" in m.get("content", "") for m in msgs)
        if has_tool and is_voice:
            buckets["tool_voice"].append(ej)
        elif has_tool:
            buckets["tool_text"].append(ej)
        elif is_voice:
            buckets["voice"].append(ej)
        else:
            buckets["text"].append(ej)

    rng = random.Random(seed)
    train, val = [], []
    for bucket in buckets.values():
        if not bucket:
            continue
        rng.shuffle(bucket)
        n_val = max(1, round(len(bucket) * val_ratio)) if len(bucket) >= 3 else 0
        val.extend(bucket[:n_val])
        train.extend(bucket[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _extraer_dpo_desde_raw(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for item in raw_items:
        if not item.get("rejected"):
            continue
        corrected = str(item.get("corrected_response") or "").strip()
        if not corrected:
            continue
        msgs = item.get("messages") or []
        sys_msg = next((m for m in msgs if m.get("role") == "system"), None)
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        asst_msg = next((m for m in reversed(msgs) if m.get("role") == "assistant" and m.get("content")), None)
        if not user_msg or not asst_msg:
            continue
        prompt = []
        if sys_msg:
            prompt.append({"role": "system", "content": sys_msg.get("content", "")})
        prompt.append({"role": "user", "content": user_msg.get("content", "")})
        pairs.append(
            redact_obj(
                {
                    "prompt": prompt,
                    "chosen": [{"role": "assistant", "content": corrected}],
                    "rejected": [{"role": "assistant", "content": asst_msg.get("content", "")}],
                }
            )
        )
    return pairs


def construir_dataset(
    seed_path: Path = DEFAULT_SEED,
    raw_path: Path = DEFAULT_RAW,
    output_path: Path = DEFAULT_OUTPUT,
    incluir_no_aprobados: bool = False,
    allow_unknown_tools: bool = False,
    val_ratio: float = 0.15,
    dpo_seed_path: Path = DEFAULT_DPO_SEED,
    train_path: Path | None = None,
    val_path: Path | None = None,
    dpo_out_path: Path | None = None,
    vision_out_path: Path | None = None,
) -> dict[str, int]:
    seed_items = _cargar_jsonl(seed_path)
    raw_items = _cargar_jsonl(raw_path)
    dpo_seed_items = _cargar_jsonl(dpo_seed_path)
    valid_tools = None if allow_unknown_tools else (_get_valid_tool_names() or None)

    filtrados_raw = [
        item
        for item in raw_items
        if (incluir_no_aprobados or item.get("approved") is True)
        and not item.get("has_image", False)
        and not item.get("rejected", False)
    ]
    omitidos_sin_revision = sum(
        1 for item in raw_items if item.get("approved") is not True and not item.get("rejected", False)
    )
    omitidos_con_imagen = sum(1 for item in raw_items if item.get("has_image", False))

    vistos: set[str] = set()
    finales: list[dict[str, Any]] = []
    descartados = 0

    for origen in [*seed_items, *filtrados_raw]:
        norm = _normalizar_conversacion(origen, valid_tools=valid_tools, apply_pii_redaction=True)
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

    _escribir_jsonl(output_path, finales)

    eff_train = train_path or output_path.with_name("dataset_train.jsonl")
    eff_val = val_path or output_path.with_name("dataset_val.jsonl")
    train_items, val_items = _stratified_split(finales, val_ratio=val_ratio)
    _escribir_jsonl(eff_train, train_items)
    _escribir_jsonl(eff_val, val_items)

    # DPO dataset (filtrado de muletillas/vacíos y deduplicado por SHA-256)
    eff_dpo = dpo_out_path or output_path.with_name("dpo_dataset.jsonl")
    dpo_seen: set[str] = set()
    dpo_all: list[dict[str, Any]] = []
    for raw_pair in [*dpo_seed_items, *_extraer_dpo_desde_raw(raw_items)]:
        pair = redact_obj(raw_pair)
        chosen_list = pair.get("chosen") if isinstance(pair, dict) else None
        if not isinstance(chosen_list, list) or not chosen_list:
            continue
        chosen_text = str(chosen_list[0].get("content") or "").strip()
        if not chosen_text:
            continue
        chosen_low = chosen_text.lower()
        if any(m in chosen_low for m in MULETILLAS_PROHIBIDAS):
            continue
        huella_dpo = hashlib.sha256(
            json.dumps(pair, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if huella_dpo in dpo_seen:
            continue
        dpo_seen.add(huella_dpo)
        dpo_all.append(pair)
    _escribir_jsonl(eff_dpo, dpo_all)

    # Vision dataset (solo registros aprobados con imagen real referenciada en disco)
    eff_vision = vision_out_path or output_path.with_name("vision_dataset.jsonl")
    vision_items = [
        redact_obj(item)
        for item in raw_items
        if item.get("approved") is True
        and item.get("has_image") is True
        and isinstance(item.get("image_path"), str)
        and Path(item["image_path"]).is_file()
    ]
    if vision_items:
        _escribir_jsonl(eff_vision, vision_items)

    con_tools = sum(1 for ej in finales if any("tool_calls" in m for m in ej["messages"]))

    return {
        "seed_leidos": len(seed_items),
        "raw_leidos": len(filtrados_raw),
        "raw_pendientes_revision": omitidos_sin_revision,
        "raw_con_imagen_omitidos": omitidos_con_imagen,
        "descartados": descartados,
        "total_final": len(finales),
        "train_split": len(train_items),
        "val_split": len(val_items),
        "con_tool_calls": con_tools,
        "dpo_total": len(dpo_all),
        "vision_total": len(vision_items),
    }


def revisar_logs_interactivo(raw_path: Path) -> None:
    """Curador CLI interactivo para aprobar, rechazar o corregir turnos reales."""
    records = _cargar_jsonl(raw_path)
    if not records:
        print(f"No hay registros en {raw_path}.")
        return
    modificados = 0
    for rec in records:
        if rec.get("approved") or rec.get("rejected"):
            continue
        msgs = rec.get("messages") or []
        u_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        a_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "assistant" and m.get("content")), "")
        print("\n" + "=" * 60)
        print(f"ID: {rec.get('id', '?')} | Voz: {rec.get('voice_mode')} | Imagen: {rec.get('has_image')}")
        print(f"Arturo     : {u_msg}")
        print(f"J.A.S.P.E.R: {a_msg}")
        choice = input("[a]probar SFT | [r]echazar (DPO) | [s]altar | [q]uit: ").strip().lower()
        if choice == "q":
            break
        if choice == "a":
            rec["approved"] = True
            rec["rejected"] = False
            modificados += 1
        elif choice == "r":
            corr = input("Respuesta ideal (Enter para solo rechazar): ").strip()
            rec["approved"] = False
            rec["rejected"] = True
            rec["corrected_response"] = corr or None
            modificados += 1

    if modificados:
        _escribir_jsonl(raw_path, records)
        print(f"\nGuardados {modificados} cambio(s) en {raw_path}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compila datasets SFT/DPO/Vision para J.A.S.P.E.R. v2.")
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--dpo-seed", type=Path, default=DEFAULT_DPO_SEED)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--all-raw", action="store_true", help="Incluye logs no aprobados (solo tras revisión manual).")
    parser.add_argument("--allow-unknown-tools", action="store_true", help="No descarta nombres de tool fuera del registro.")
    parser.add_argument("--review", action="store_true", help="Inicia revisión interactiva de raw_logs.jsonl.")
    args = parser.parse_args()

    if args.review:
        revisar_logs_interactivo(args.raw)
        return

    stats = construir_dataset(
        seed_path=args.seed,
        raw_path=args.raw,
        output_path=args.output,
        incluir_no_aprobados=args.all_raw,
        allow_unknown_tools=args.allow_unknown_tools,
        val_ratio=args.val_ratio,
        dpo_seed_path=args.dpo_seed,
    )
    print("Datasets J.A.S.P.E.R. v2 compilados:")
    for k, v in stats.items():
        print(f"  - {k:24s}: {v}")


if __name__ == "__main__":
    main()
