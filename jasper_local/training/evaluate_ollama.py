"""Evaluación comparativa, local y revisable de modelos Ollama para J.A.S.P.E.R."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ollama

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG, SYSTEM_PROMPT

TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = TRAINING_DIR / "evaluation_cases.jsonl"
DEFAULT_OUTPUT = TRAINING_DIR / "evaluation_results.json"


def load_cases(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el set de evaluación: {path}")

    cases: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido en {path}, línea {line_number}: {exc}") from exc
            if not isinstance(record, dict) or not all(
                isinstance(record.get(key), str) and record[key].strip()
                for key in ("id", "prompt", "rubric")
            ):
                raise ValueError(
                    f"Caso inválido en {path}, línea {line_number}: requiere id, prompt y rubric."
                )
            cases.append(record)

    if not cases:
        raise ValueError(f"El set de evaluación está vacío: {path}")
    return cases


def evaluate_models(
    cases: list[dict[str, str]], model_names: list[str], output_path: Path
) -> dict[str, Any]:
    client = ollama.Client(host=CONFIG.ollama_host)
    results = []

    for case in cases:
        responses: dict[str, str] = {}
        for model_name in model_names:
            try:
                response = client.chat(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": case["prompt"]},
                    ],
                    options={"num_ctx": CONFIG.num_ctx, "temperature": 0},
                    keep_alive=CONFIG.keep_alive,
                )
                responses[model_name] = (response.message.content or "").strip()
            except Exception as exc:
                raise RuntimeError(
                    f"Falló la evaluación del caso '{case['id']}' con '{model_name}': {exc}"
                ) from exc

        results.append(
            {
                "id": case["id"],
                "prompt": case["prompt"],
                "rubric": case["rubric"],
                "responses": responses,
            }
        )

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": model_names,
        "cases": results,
        "note": "Evaluación textual para revisión humana; no mide percepción visual ni ejecución de herramientas.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara respuestas de modelos Ollama en casos de regresión textual."
    )
    parser.add_argument("--model", default=CONFIG.model, help="Modelo principal.")
    parser.add_argument("--compare-model", help="Segundo modelo opcional para comparación.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.model.strip() or (
        args.compare_model is not None and not args.compare_model.strip()
    ):
        parser.error("Los nombres de modelo no pueden estar vacíos.")

    models = [args.model]
    if args.compare_model and args.compare_model != args.model:
        models.append(args.compare_model)
    report = evaluate_models(load_cases(args.cases), models, args.output)
    print(
        f"Evaluación completada: {len(report['cases'])} casos, "
        f"{len(report['models'])} modelo(s). Revisa {args.output} con la rúbrica."
    )


if __name__ == "__main__":
    main()
