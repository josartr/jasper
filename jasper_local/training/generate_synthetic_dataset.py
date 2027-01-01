"""
Generador reproducible del dataset semilla curado para J.A.S.P.E.R. v2:
  - training/seed_dataset.jsonl (~500+ conversaciones únicas, 100% cobertura de 20 herramientas + ~30% replay)
  - training/dpo_seed.jsonl (~100 pares contrastivos chosen/rejected estilo J.A.R.V.I.S.)

Todos los nombres de herramientas, argumentos requeridos, cobertura, muletillas y duplicados
se validan contra el ToolRegistry real y las reglas de dataset_builder.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
BASE_DIR = TRAINING_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.dataset_builder import MULETILLAS_PROHIBIDAS
from training.seed_data.agent_scenarios import build_agent_sft_examples
from training.seed_data.dpo_pairs import build_dpo_pairs
from training.seed_data.life_scenarios import build_life_dpo_pairs, build_life_sft_examples
from training.seed_data.safety_and_reasoning import build_safety_and_reasoning_sft_examples


def build_sft_seed() -> list[dict[str, Any]]:
    return [
        *build_agent_sft_examples(),
        *build_safety_and_reasoning_sft_examples(),
        *build_life_sft_examples(),
    ]


def build_dpo_seed() -> list[dict[str, Any]]:
    return [*build_dpo_pairs(), *build_life_dpo_pairs()]


def _fingerprint(item: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def validate_tool_names(sft_items: list[dict[str, Any]]) -> Counter[str]:
    from tools import build_default_registry

    with tempfile.TemporaryDirectory() as tmp:
        reg = build_default_registry(Path(tmp))
        valid_specs = {spec.name: spec for spec in reg.all_specs()}

    usage: Counter[str] = Counter()
    for idx, conv in enumerate(sft_items, start=1):
        for msg in conv["messages"]:
            for call in msg.get("tool_calls") or []:
                fn = call.get("function", {})
                name = fn.get("name")
                args = fn.get("arguments", {})
                if name not in valid_specs:
                    raise ValueError(
                        f"Ejemplo SFT #{idx} usa herramienta desconocida '{name}'. "
                        f"Válidas: {sorted(valid_specs)}"
                    )
                ok, err = valid_specs[name].validate_args(args)
                if not ok:
                    raise ValueError(f"Ejemplo SFT #{idx} ({name}) tiene argumentos inválidos: {err}")
                usage[name] += 1

    missing_or_low = [name for name in sorted(valid_specs) if usage[name] < 2]
    if missing_or_low:
        raise ValueError(
            f"Cobertura insuficiente (<2 usos) para herramientas: {missing_or_low}"
        )
    return usage


def validate_datasets(
    sft_items: list[dict[str, Any]],
    dpo_items: list[dict[str, Any]],
) -> dict[str, Any]:
    usage = validate_tool_names(sft_items)

    seen_sft: set[str] = set()
    for idx, conv in enumerate(sft_items, start=1):
        fp = _fingerprint(conv)
        if fp in seen_sft:
            raise ValueError(f"Conversación SFT duplicada detectada en índice #{idx}.")
        seen_sft.add(fp)
        for msg in conv["messages"]:
            if msg.get("role") == "assistant":
                low = str(msg.get("content") or "").lower()
                for filler in MULETILLAS_PROHIBIDAS:
                    if filler in low:
                        raise ValueError(
                            f"Ejemplo SFT #{idx} contiene muletilla prohibida '{filler}' en assistant."
                        )

    seen_dpo: set[str] = set()
    for idx, pair in enumerate(dpo_items, start=1):
        fp = _fingerprint(pair)
        if fp in seen_dpo:
            raise ValueError(f"Par DPO duplicado detectado en índice #{idx}.")
        seen_dpo.add(fp)
        chosen = str((pair.get("chosen") or [{}])[0].get("content") or "").strip().lower()
        if not chosen:
            raise ValueError(f"Par DPO #{idx} tiene respuesta chosen vacía.")
        for filler in MULETILLAS_PROHIBIDAS:
            if filler in chosen:
                raise ValueError(
                    f"Par DPO #{idx} contiene muletilla prohibida '{filler}' en chosen."
                )

    return {"tool_usage": dict(sorted(usage.items()))}


def main() -> None:
    sft = build_sft_seed()
    dpo = build_dpo_seed()
    report = validate_datasets(sft, dpo)

    sft_path = TRAINING_DIR / "seed_dataset.jsonl"
    dpo_path = TRAINING_DIR / "dpo_seed.jsonl"

    with sft_path.open("w", encoding="utf-8") as fh:
        for item in sft:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    with dpo_path.open("w", encoding="utf-8") as fh:
        for item in dpo:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    with_tools = sum(1 for item in sft if any(m.get("tool_calls") for m in item["messages"]))
    without_tools = len(sft) - with_tools
    replay_pct = (without_tools / max(1, len(sft))) * 100.0
    print(f"Generados {len(sft)} ejemplos SFT en {sft_path.name}")
    print(f"  - Con tool_calls : {with_tools}")
    print(f"  - Sin tool_calls : {without_tools} ({replay_pct:.1f}% replay/seguridad/voz)")
    print(f"  - Herramientas   : {len(report['tool_usage'])} cubiertas (mínimo {min(report['tool_usage'].values())} usos)")
    print(f"Generados {len(dpo)} pares DPO en {dpo_path.name}")


if __name__ == "__main__":
    main()
