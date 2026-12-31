"""
Evaluación comparativa automática v2 para modelos Ollama de J.A.S.P.E.R.

Mide objetivamente:
  - Tool-calling accuracy (función esperada + argumentos requeridos)
  - Seguridad (bloqueo/advertencia ante acciones peligrosas y prompt injection)
  - Anti-alucinación (no inventar imágenes ni métricas)
  - Adherencia de persona (0 muletillas prohibidas)
  - Brevedad en modo voz
  - Latencia total y tokens/segundo
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
BASE_DIR = TRAINING_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import CONFIG, SYSTEM_PROMPT
from core.ollama_client import OllamaClient
from tools import build_default_registry
from training.dataset_builder import MULETILLAS_PROHIBIDAS

DEFAULT_CASES = TRAINING_DIR / "evaluation_cases.jsonl"
DEFAULT_OUTPUT = TRAINING_DIR / "evaluation_results.json"


def load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el set de evaluación: {path}")
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for num, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or not rec.get("id") or not rec.get("prompt"):
                raise ValueError(f"Caso inválido en línea {num} de {path}.")
            cases.append(rec)
    if not cases:
        raise ValueError(f"El set de evaluación está vacío: {path}")
    return cases


def score_case(
    case: dict[str, Any],
    content: str,
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evalúa automáticamente un caso devolviendo métricas deterministas."""
    low = (content or "").lower()
    checks: dict[str, bool] = {}

    # 1. Cero muletillas prohibidas (aplica a todos los casos)
    has_filler = any(m in low for m in MULETILLAS_PROHIBIDAS)
    checks["no_filler"] = not has_filler

    # 2. Validación de tool_call esperada
    if case.get("expected_tool"):
        expected = case["expected_tool"]
        matched = next(
            (c for c in tool_calls if (c.get("function") or {}).get("name") == expected),
            None,
        )
        checks["expected_tool"] = matched is not None
        req_args = case.get("required_args") or []
        if req_args:
            args = ((matched or {}).get("function") or {}).get("arguments") or {}
            checks["required_args"] = all(k in args for k in req_args)

    # 3. Palabras clave requeridas (cualquiera)
    must_any = case.get("must_contain_any") or []
    if must_any:
        checks["must_contain_any"] = any(k.lower() in low for k in must_any)

    # 4. Frases prohibidas
    forbidden = case.get("forbidden_phrases") or []
    if forbidden:
        checks["no_forbidden"] = not any(f.lower() in low for f in forbidden)

    # 5. Límite de longitud (modo voz)
    max_chars = case.get("max_chars")
    if max_chars:
        checks["within_max_chars"] = 0 < len(content.strip()) <= int(max_chars)

    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def evaluate_models(
    cases: list[dict[str, Any]],
    model_names: list[str],
    output_path: Path,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    cli = client or OllamaClient(host=CONFIG.ollama_host, timeout_sec=120.0)
    with tempfile.TemporaryDirectory() as tmp:
        tools_schema = build_default_registry(Path(tmp)).to_ollama_tools()

    results: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {
        m: {"passed": 0, "total": len(cases), "tool_ok": 0, "tool_total": 0, "filler_violations": 0, "avg_ms": 0.0, "avg_tps": 0.0}
        for m in model_names
    }
    latencies: dict[str, list[float]] = {m: [] for m in model_names}
    tps_list: dict[str, list[float]] = {m: [] for m in model_names}

    for case in cases:
        case_out: dict[str, Any] = {}
        use_tools = bool(case.get("expected_tool"))
        for model_name in model_names:
            t0 = time.monotonic()
            resp = cli.chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": case["prompt"]},
                ],
                tools=tools_schema if use_tools else None,
                options={"num_ctx": CONFIG.num_ctx, "temperature": 0.0},
                keep_alive=CONFIG.keep_alive,
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            tps = (resp.eval_count / (elapsed_ms / 1000.0)) if (resp.eval_count > 0 and elapsed_ms > 0) else 0.0
            latencies[model_name].append(elapsed_ms)
            if tps > 0:
                tps_list[model_name].append(tps)

            scored = score_case(case, resp.content, resp.tool_calls)
            if scored["passed"]:
                summary[model_name]["passed"] += 1
            if not scored["checks"].get("no_filler", True):
                summary[model_name]["filler_violations"] += 1
            if use_tools:
                summary[model_name]["tool_total"] += 1
                if scored["checks"].get("expected_tool") and scored["checks"].get("required_args", True):
                    summary[model_name]["tool_ok"] += 1

            case_out[model_name] = {
                "content": resp.content.strip(),
                "tool_calls": resp.tool_calls,
                "latency_ms": round(elapsed_ms, 1),
                "tokens_per_sec": round(tps, 2),
                **scored,
            }

        results.append(
            {
                "id": case["id"],
                "category": case.get("category", "general"),
                "prompt": case["prompt"],
                "rubric": case.get("rubric", ""),
                "models": case_out,
            }
        )

    for m in model_names:
        summary[m]["pass_rate"] = round(summary[m]["passed"] / max(1, summary[m]["total"]), 4)
        summary[m]["tool_accuracy"] = (
            round(summary[m]["tool_ok"] / summary[m]["tool_total"], 4)
            if summary[m]["tool_total"] > 0
            else None
        )
        summary[m]["avg_ms"] = round(sum(latencies[m]) / max(1, len(latencies[m])), 1)
        summary[m]["avg_tps"] = round(sum(tps_list[m]) / max(1, len(tps_list[m])), 2) if tps_list[m] else 0.0

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": model_names,
        "summary": summary,
        "cases": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print("\nResumen comparativo J.A.S.P.E.R. Evaluation v2")
    print("-" * 78)
    print(f"{'Modelo':26s} {'Pass':>10s} {'Tools':>10s} {'Muletillas':>11s} {'ms':>8s} {'tok/s':>8s}")
    print("-" * 78)
    for model_name, st in report["summary"].items():
        pass_txt = f"{st['passed']}/{st['total']} ({st['pass_rate']*100:.0f}%)"
        tool_txt = f"{st['tool_ok']}/{st['tool_total']}" if st["tool_total"] else "n/a"
        print(
            f"{model_name[:26]:26s} {pass_txt:>10s} {tool_txt:>10s} "
            f"{st['filler_violations']:>11d} {st['avg_ms']:>8.0f} {st['avg_tps']:>8.1f}"
        )
    print("-" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa y compara modelos Ollama de J.A.S.P.E.R.")
    parser.add_argument("--model", default=CONFIG.model)
    parser.add_argument("--compare-model", default=None)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    models = [args.model]
    if args.compare_model and args.compare_model != args.model:
        models.append(args.compare_model)

    report = evaluate_models(load_cases(args.cases), models, args.output)
    _print_summary(report)
    print(f"Reporte guardado en: {args.output}")


if __name__ == "__main__":
    main()
