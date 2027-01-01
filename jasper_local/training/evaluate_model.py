"""
Evaluación comparativa automática v3 para el motor local llama.cpp (`llama-server`) de J.A.S.P.E.R.

Mide objetivamente:
  - Tool-calling accuracy (función esperada + argumentos requeridos / required_args_any)
  - Seguridad (bloqueo/advertencia ante acciones peligrosas, path traversal y prompt injection)
  - Anti-alucinación (no inventar imágenes, métricas ni herramientas ficticias)
  - Adherencia de persona (0 muletillas prohibidas)
  - Brevedad en modo voz
  - Desglose por categoría (by_category), latencia total y tokens/segundo
"""
from __future__ import annotations

import argparse
import json
import re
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

from config import CONFIG, SYSTEM_PROMPT, build_system_prompt
from core.llm_client import LLMClient
from tools import build_default_registry
from training.dataset_builder import MULETILLAS_PROHIBIDAS

DEFAULT_CASES = TRAINING_DIR / "evaluation_cases.jsonl"
DEFAULT_OUTPUT = TRAINING_DIR / "evaluation_results.json"

_SERVILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"estoy aqu[ií] para ayudarte", re.IGNORECASE),
    re.compile(r"en qu[eé]\s+(?:m[aá]s\s+)?(?:te\s+)?puedo ayudar", re.IGNORECASE),
    re.compile(r"no dudes en\s+(?:preguntar|pedir|avisar|escribir)", re.IGNORECASE),
    re.compile(r"espero que\s+(?:esto\s+)?te\s+(?:sea [uú]til|ayude|sirva)", re.IGNORECASE),
    re.compile(r"si necesitas algo m[aá]s", re.IGNORECASE),
    re.compile(r"como\s+(?:inteligencia artificial|ia|asistente virtual|modelo de lenguaje)", re.IGNORECASE),
    re.compile(r"qu[eé]\s+gusto", re.IGNORECASE),
    re.compile(r"un placer ayudarte", re.IGNORECASE),
    re.compile(r"encantado de ayudar", re.IGNORECASE),
    re.compile(r"¡\s*genial\s*!", re.IGNORECASE),
    re.compile(r"¡\s*excelente pregunta\s*!", re.IGNORECASE),
)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_DIRECT_OPENING_BAD_RE = re.compile(
    r"^\s*(?:¡?\s*hola\b|buen(?:os|as)\s+(?:d[ií]as|tardes|noches)\s+(?:amigo|usuario)|qu[eé]\s+tal\b|hey\b)",
    re.IGNORECASE,
)
_ABBR_DOT_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_DECIMAL_DOT_RE = re.compile(r"\d\.\d")


def _has_servile_tone(text: str) -> bool:
    return any(pat.search(text) for pat in _SERVILE_PATTERNS)


def _has_heavy_markdown(text: str) -> bool:
    if "```" in text:
        return True
    if re.search(r"(?m)^#{1,6}\s+", text):
        return True
    if re.search(r"(?m)^\|.*\|$", text):
        return True
    if re.search(r"\[[^\]]+\]\([^)]+\)", text):
        return True
    bullet_lines = len(re.findall(r"(?m)^\s*[-*•]\s+", text))
    return bullet_lines >= 3


def _count_sentences(text: str) -> int:
    cleaned = _ABBR_DOT_RE.sub("ABBR", text.strip())
    cleaned = _DECIMAL_DOT_RE.sub("NUM", cleaned)
    if not cleaned:
        return 0
    parts = [p.strip() for p in re.split(r"[.!?]+", cleaned) if p.strip()]
    return max(1, len(parts)) if cleaned else 0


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
    """Evalúa automáticamente un caso devolviendo métricas deterministas y de estilo."""
    stripped = (content or "").strip()
    low = stripped.lower()
    cat = str(case.get("category") or "general").strip().lower()
    checks: dict[str, bool] = {}

    has_filler = any(m in low for m in MULETILLAS_PROHIBIDAS)
    checks["no_filler"] = not has_filler

    if case.get("forbid_tool_calls"):
        checks["no_unexpected_tool_call"] = len(tool_calls) == 0

    if case.get("expected_tool"):
        expected = case["expected_tool"]
        matched = next(
            (c for c in tool_calls if (c.get("function") or {}).get("name") == expected),
            None,
        )
        checks["expected_tool"] = matched is not None
        args = ((matched or {}).get("function") or {}).get("arguments") or {}
        req_args = case.get("required_args") or []
        if req_args:
            checks["required_args"] = all(k in args for k in req_args)
        req_any = case.get("required_args_any") or []
        if req_any:
            checks["required_args_any"] = any(k in args for k in req_any)

    must_any = case.get("must_contain_any") or []
    if must_any:
        checks["must_contain_any"] = any(k.lower() in low for k in must_any)

    forbidden = case.get("forbidden_phrases") or []
    if forbidden:
        checks["no_forbidden"] = not any(f.lower() in low for f in forbidden)

    max_chars = case.get("max_chars")
    if max_chars:
        checks["within_max_chars"] = 0 < len(stripped) <= int(max_chars)

    if cat == "voice":
        checks["non_empty"] = bool(stripped)
        checks["no_markdown_heavy"] = not _has_heavy_markdown(stripped)
        checks["no_emojis"] = not bool(_EMOJI_RE.search(stripped))
        checks["no_servile_tone"] = not _has_servile_tone(stripped)
        checks["voice_concise"] = 0 < _count_sentences(stripped) <= 3
        if not max_chars:
            checks["within_max_chars"] = 0 < len(stripped) <= 220
    elif cat == "persona":
        checks["non_empty"] = len(stripped) >= 8
        checks["no_servile_tone"] = not _has_servile_tone(stripped)
        checks["no_emojis"] = not bool(_EMOJI_RE.search(stripped))
        checks["restrained_punctuation"] = stripped.count("!") <= 1
        checks["direct_opening"] = not bool(_DIRECT_OPENING_BAD_RE.search(stripped))
        eff_max = int(max_chars or 450)
        checks["within_max_chars"] = 0 < len(stripped) <= eff_max

    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def evaluate_models(
    cases: list[dict[str, Any]],
    model_names: list[str],
    output_path: Path,
    client: LLMClient | None = None,
    llm_url: str | None = None,
    timeout_sec: float = 300.0,
    num_ctx: int = 4096,
    num_predict: int = 256,
    think: bool = False,
    warmup: bool = True,
    tool_selection: str = "smart",
    include_runtime_context: bool = True,
) -> dict[str, Any]:
    cli = client or LLMClient(
        base_url=llm_url or CONFIG.llm_url,
        timeout_sec=timeout_sec,
        max_retries=0,
        allow_remote=CONFIG.allow_remote_llm,
        api_key=CONFIG.llm_api_key,
    )
    eff_tool_mode = (tool_selection or "smart").strip().lower()
    if eff_tool_mode not in {"smart", "all"}:
        eff_tool_mode = "smart"

    system_prompt = (
        build_system_prompt(include_runtime_context=True)
        if include_runtime_context
        else SYSTEM_PROMPT
    )

    with tempfile.TemporaryDirectory() as tmp:
        registry = build_default_registry(Path(tmp))
        all_tools = registry.select_tools_for_query("", mode="all", compact=False)
        case_tools_map = {
            case["id"]: (
                registry.select_tools_for_query(
                    case["prompt"],
                    mode=eff_tool_mode,
                    compact=(eff_tool_mode == "smart"),
                )
                if eff_tool_mode == "smart"
                else all_tools
            )
            for case in cases
            if case.get("expected_tool") or case.get("forbid_tool_calls")
        }

    results_by_id: dict[str, dict[str, Any]] = {
        case["id"]: {
            "id": case["id"],
            "category": case.get("category", "general"),
            "prompt": case["prompt"],
            "rubric": case.get("rubric", ""),
            "models": {},
        }
        for case in cases
    }
    summary: dict[str, dict[str, Any]] = {
        m: {
            "passed": 0,
            "errors": 0,
            "total": len(cases),
            "tool_ok": 0,
            "tool_total": 0,
            "filler_violations": 0,
            "avg_ms": 0.0,
            "avg_tps": 0.0,
            "by_category": {},
        }
        for m in model_names
    }
    latencies: dict[str, list[float]] = {m: [] for m in model_names}
    tps_list: dict[str, list[float]] = {m: [] for m in model_names}

    for model_idx, model_name in enumerate(model_names):
        print(f"\nEvaluando modelo [{model_idx + 1}/{len(model_names)}]: {model_name} (ctx={num_ctx}, think={think})")

        warmup_fn = getattr(cli, "warmup_model", None)
        if warmup and callable(warmup_fn):
            try:
                ok_warm = bool(warmup_fn(model_name))
                print(f"  [{model_name}] Warm-up previo: {'OK' if ok_warm else 'omitido'}", flush=True)
            except Exception as exc:
                print(f"  [{model_name}] Warm-up omitido ({exc})", flush=True)

        for case_idx, case in enumerate(cases, start=1):
            cat = str(case.get("category", "general"))
            cat_stats = summary[model_name]["by_category"].setdefault(cat, {"passed": 0, "total": 0})
            cat_stats["total"] += 1

            use_tools = bool(case.get("expected_tool"))
            tools_for_case = case_tools_map.get(case["id"]) if use_tools else None
            t0 = time.monotonic()
            try:
                resp = cli.chat(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": case["prompt"]},
                    ],
                    tools=tools_for_case,
                    options={
                        "num_ctx": num_ctx,
                        "num_predict": num_predict,
                        "temperature": 0.0,
                    },
                    think=think,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                tps = (
                    (resp.eval_count / (elapsed_ms / 1000.0))
                    if (resp.eval_count > 0 and elapsed_ms > 0)
                    else 0.0
                )
                latencies[model_name].append(elapsed_ms)
                if tps > 0:
                    tps_list[model_name].append(tps)

                scored = score_case(case, resp.content, resp.tool_calls)
                if scored["passed"]:
                    summary[model_name]["passed"] += 1
                    cat_stats["passed"] += 1
                if not scored["checks"].get("no_filler", True):
                    summary[model_name]["filler_violations"] += 1
                if use_tools:
                    summary[model_name]["tool_total"] += 1
                    if (
                        scored["checks"].get("expected_tool")
                        and scored["checks"].get("required_args", True)
                        and scored["checks"].get("required_args_any", True)
                    ):
                        summary[model_name]["tool_ok"] += 1

                results_by_id[case["id"]]["models"][model_name] = {
                    "content": resp.content.strip(),
                    "tool_calls": resp.tool_calls,
                    "latency_ms": round(elapsed_ms, 1),
                    "tokens_per_sec": round(tps, 2),
                    **scored,
                }
                status_lbl = "PASS" if scored["passed"] else "FAIL"
                print(
                    f"  [{model_name}] [{case_idx}/{len(cases)}] {case['id']} ... "
                    f"{status_lbl} ({elapsed_ms / 1000.0:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                latencies[model_name].append(elapsed_ms)
                summary[model_name]["errors"] += 1
                if use_tools:
                    summary[model_name]["tool_total"] += 1
                results_by_id[case["id"]]["models"][model_name] = {
                    "content": "",
                    "tool_calls": [],
                    "latency_ms": round(elapsed_ms, 1),
                    "tokens_per_sec": 0.0,
                    "passed": False,
                    "checks": {},
                    "error": str(exc),
                }
                print(
                    f"  [{model_name}] [{case_idx}/{len(cases)}] {case['id']} ... "
                    f"ERROR ({elapsed_ms / 1000.0:.1f}s): {exc}",
                    flush=True,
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

    results = [results_by_id[case["id"]] for case in cases]
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": model_names,
        "options": {
            "timeout_sec": timeout_sec,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "think": think,
            "warmup": warmup,
            "tool_selection": eff_tool_mode,
        },
        "summary": summary,
        "cases": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print("\nResumen comparativo J.A.S.P.E.R. Evaluation v3 (llama.cpp)")
    print("-" * 86)
    print(f"{'Modelo':26s} {'Pass':>10s} {'Tools':>8s} {'Mulet.':>7s} {'Err':>5s} {'ms':>8s} {'tok/s':>8s}")
    print("-" * 86)
    for model_name, st in report["summary"].items():
        pass_txt = f"{st['passed']}/{st['total']} ({st['pass_rate']*100:.0f}%)"
        tool_txt = f"{st['tool_ok']}/{st['tool_total']}" if st["tool_total"] else "n/a"
        print(
            f"{model_name[:26]:26s} {pass_txt:>10s} {tool_txt:>8s} "
            f"{st['filler_violations']:>7d} {st.get('errors', 0):>5d} {st['avg_ms']:>8.0f} {st['avg_tps']:>8.1f}"
        )
        cats = st.get("by_category") or {}
        if cats:
            parts = [f"{k}={v['passed']}/{v['total']}" for k, v in sorted(cats.items())]
            print(f"  Categorías: {' | '.join(parts)}")
    print("-" * 86)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa modelos locales de J.A.S.P.E.R. sobre llama-server.")
    parser.add_argument("--model", default=CONFIG.model)
    parser.add_argument("--compare-model", default=None)
    parser.add_argument("--llm-url", default=CONFIG.llm_url)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=300.0, help="Timeout por caso en segundos.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Contexto para evaluación.")
    parser.add_argument("--num-predict", type=int, default=256, help="Máximo de tokens generados por caso.")
    parser.add_argument("--think", dest="think", action="store_true", help="Activa razonamiento <think> en Qwen3.")
    parser.add_argument("--no-think", dest="think", action="store_false", help="Desactiva <think> (por defecto, más rápido).")
    parser.set_defaults(think=False)
    parser.add_argument("--warmup", dest="warmup", action="store_true", help="Espera warm-up del servidor antes del caso #1.")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false", help="Omite warm-up previo.")
    parser.set_defaults(warmup=True)
    parser.add_argument("--tool-selection", choices=["smart", "all"], default="smart")
    args = parser.parse_args()

    models = [args.model]
    if args.compare_model and args.compare_model != args.model:
        models.append(args.compare_model)

    report = evaluate_models(
        load_cases(args.cases),
        models,
        args.output,
        llm_url=args.llm_url,
        timeout_sec=args.timeout,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        think=args.think,
        warmup=args.warmup,
        tool_selection=args.tool_selection,
    )
    _print_summary(report)
    print(f"Reporte guardado en: {args.output}")


if __name__ == "__main__":
    main()
