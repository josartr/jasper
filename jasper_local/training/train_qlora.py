"""
Entrenamiento QLoRA v2 para J.A.S.P.E.R. sobre Qwen3-VL (8B o 4B) con Unsloth.

Modos soportados:
  - sft        : Supervised Fine-Tuning (Texto + Tool Calling) con assistant-only loss,
                 rsLoRA, validación por época, Early Stopping e inyección unificada de <tools>.
  - vision-sft : SFT Multimodal real (imágenes + texto) con UnslothVisionDataCollator.
  - dpo        : Direct Preference Optimization (chosen vs rejected) sobre el adaptador SFT.

Uso en Google Colab (GPU T4/L4/A100):
  python train_qlora.py --mode sft --preset auto --model-size 8b --dataset dataset_train.jsonl --val-dataset dataset_val.jsonl
  python train_qlora.py --mode dpo --preset auto --model-size 8b --dataset dpo_dataset.jsonl --adapter-dir ./jasper_sft_out --export-gguf --copy-to-drive-dir /content/drive/MyDrive/JASPER_Models/v2
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
BASE_DIR = TRAINING_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from training.prompt_format import format_qwen3_chatml, get_canonical_tools, render_runtime_config

MODEL_PRESETS: dict[str, str] = {
    "8b": "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit",
    "4b": "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit",
}
DEFAULT_BASE_MODEL = MODEL_PRESETS["8b"]

GPU_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "t4": {
        "sft": {
            "max_seq_len": 3072,
            "batch_size": 1,
            "grad_accum": 8,
            "lora_r": 32,
            "lora_alpha": 64,
            "lr": 1.5e-4,
            "epochs": 3,
            "use_rslora": True,
        },
        "dpo": {
            "max_seq_len": 1536,
            "batch_size": 1,
            "grad_accum": 8,
            "lr": 4e-5,
            "epochs": 1,
            "beta": 0.1,
        },
        "vision-sft": {
            "max_seq_len": 2048,
            "batch_size": 1,
            "grad_accum": 8,
            "lora_r": 16,
            "lora_alpha": 32,
            "lr": 1e-4,
            "epochs": 2,
        },
    },
    "l4": {
        "sft": {
            "max_seq_len": 4096,
            "batch_size": 2,
            "grad_accum": 4,
            "lora_r": 32,
            "lora_alpha": 64,
            "lr": 1.5e-4,
            "epochs": 3,
            "use_rslora": True,
        },
        "dpo": {
            "max_seq_len": 2048,
            "batch_size": 2,
            "grad_accum": 4,
            "lr": 4e-5,
            "epochs": 1,
            "beta": 0.1,
        },
        "vision-sft": {
            "max_seq_len": 2048,
            "batch_size": 2,
            "grad_accum": 4,
            "lora_r": 16,
            "lora_alpha": 32,
            "lr": 1e-4,
            "epochs": 2,
        },
    },
    "a100": {
        "sft": {
            "max_seq_len": 4096,
            "batch_size": 4,
            "grad_accum": 4,
            "lora_r": 64,
            "lora_alpha": 128,
            "lr": 1.2e-4,
            "epochs": 3,
            "use_rslora": True,
        },
        "dpo": {
            "max_seq_len": 2048,
            "batch_size": 2,
            "grad_accum": 4,
            "lr": 3e-5,
            "epochs": 1,
            "beta": 0.1,
        },
        "vision-sft": {
            "max_seq_len": 3072,
            "batch_size": 2,
            "grad_accum": 4,
            "lora_r": 32,
            "lora_alpha": 64,
            "lr": 1e-4,
            "epochs": 2,
        },
    },
}

_PRESET_FLAG_MAP: dict[str, tuple[str, ...]] = {
    "max_seq_len": ("--max-seq-len",),
    "batch_size": ("--batch-size",),
    "grad_accum": ("--grad-accum",),
    "lora_r": ("--lora-r",),
    "lora_alpha": ("--lora-alpha",),
    "lora_dropout": ("--lora-dropout",),
    "lr": ("--lr",),
    "epochs": ("--epochs",),
    "beta": ("--beta",),
    "use_rslora": ("--use-rslora", "--no-rslora"),
}

VALID_ROLES = {"system", "user", "assistant", "tool"}

_KWARG_ALIASES: dict[str, tuple[str, ...]] = {
    "max_seq_length": ("max_length",),
    "max_length": ("max_seq_length",),
    "eval_strategy": ("evaluation_strategy",),
    "evaluation_strategy": ("eval_strategy",),
    "processing_class": ("tokenizer",),
    "tokenizer": ("processing_class",),
}


def detect_gpu_preset(vram_gb: float, gpu_name: str = "") -> str:
    """Selecciona el preset óptimo de GPU según VRAM y nombre."""
    low = (gpu_name or "").lower()
    if "a100" in low or vram_gb >= 35.0:
        return "a100"
    if "l4" in low or vram_gb >= 20.0:
        return "l4"
    return "t4"


def apply_gpu_preset(
    args: argparse.Namespace,
    preset_name: str,
    explicit_flags: set[str],
) -> argparse.Namespace:
    """Aplica hiperparámetros de GPU_PRESETS respetando overrides explícitos de CLI."""
    preset_modes = GPU_PRESETS.get(preset_name)
    if not preset_modes:
        return args
    values = preset_modes.get(args.mode, {})
    for attr, val in values.items():
        cli_flags = _PRESET_FLAG_MAP.get(attr, ())
        if any(flag in explicit_flags for flag in cli_flags):
            continue
        setattr(args, attr, val)
    return args


def _extract_explicit_flags(argv: list[str]) -> set[str]:
    flags: set[str] = set()
    for token in argv:
        if token.startswith("--"):
            flags.add(token.split("=", 1)[0])
    return flags


def _build_compatible_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Adapta nombres de argumentos entre distintas versiones de TRL/Transformers/Unsloth."""
    if dataclasses.is_dataclass(cls):
        accepted = {f.name for f in dataclasses.fields(cls)}
        accepts_var_kw = False
    else:
        sig = inspect.signature(cls.__init__ if inspect.isclass(cls) else cls)
        accepted = {
            name
            for name, param in sig.parameters.items()
            if name != "self"
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )

    adapted: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in accepted:
            adapted[key] = value
            continue
        aliases = _KWARG_ALIASES.get(key, ())
        matched_alias = next((alias for alias in aliases if alias in accepted), None)
        if matched_alias is not None:
            adapted[matched_alias] = value
        elif accepts_var_kw:
            adapted[key] = value
    return adapted


def cargar_ejemplos_jsonl(ruta: Path) -> list[dict[str, Any]]:
    if not ruta.is_file():
        raise FileNotFoundError(f"Dataset no encontrado: {ruta}")
    filas: list[dict[str, Any]] = []
    with ruta.open("r", encoding="utf-8") as fh:
        for num, linea in enumerate(fh, start=1):
            linea = linea.strip()
            if not linea:
                continue
            obj = json.loads(linea)
            if not isinstance(obj, dict):
                raise ValueError(f"Registro inválido en {ruta}, línea {num}.")
            filas.append(obj)
    if not filas:
        raise ValueError(f"El dataset {ruta} está vacío.")
    return filas


def formatear_chatml_qwen(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    include_tools: bool = True,
) -> str:
    """Wrapper compatible hacia prompt_format.format_qwen3_chatml."""
    return format_qwen3_chatml(messages, tools=tools, include_tools_in_system=include_tools)


def _load_model(
    model_name: str,
    max_seq_length: int,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    finetune_vision: bool = False,
    use_rslora: bool = True,
):
    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    if not getattr(model, "peft_config", None):
        peft_kwargs = _build_compatible_kwargs(
            FastVisionModel.get_peft_model,
            {
                "finetune_vision_layers": finetune_vision,
                "finetune_language_layers": True,
                "finetune_attention_modules": True,
                "finetune_mlp_modules": True,
                "r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
                "use_rslora": use_rslora,
                "bias": "none",
                "random_state": 42,
            },
        )
        model = FastVisionModel.get_peft_model(model, **peft_kwargs)
    if hasattr(FastVisionModel, "for_training"):
        FastVisionModel.for_training(model)
    return model, tokenizer


def _save_manifest_and_runtime_config(
    args: argparse.Namespace,
    examples_count: int,
    val_count: int,
    torch_mod: Any,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "base_model": args.base_model,
        "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": dataset_hash,
        "train_examples": examples_count,
        "val_examples": val_count,
        "hyperparameters": {
            "preset": args.preset,
            "model_size": args.model_size,
            "max_seq_len": args.max_seq_len,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "learning_rate": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "use_rslora": args.use_rslora,
            "assistant_only_loss": not args.full_loss,
            "finetune_vision": args.finetune_vision,
            "quantization": args.quant,
            "beta_dpo": args.beta if args.mode == "dpo" else None,
        },
        "runtime": {
            "torch": torch_mod.__version__,
            "cuda": torch_mod.version.cuda,
            "gpu": torch_mod.cuda.get_device_name(0),
        },
    }
    (args.output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    gguf_name = f"./jasper-qwen3-vl-{args.quant}.gguf"
    rt_cfg = render_runtime_config(
        gguf_filename=gguf_name,
        num_ctx=8192,
        temperature=0.25,
        quant=args.quant,
        model_size=args.model_size,
    )
    (args.output_dir / "runtime_config.json").write_text(
        json.dumps(rt_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _run_sft(args: argparse.Namespace, torch_mod: Any) -> None:
    from datasets import Dataset
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    tools = [] if args.no_tools_in_prompt else get_canonical_tools()
    train_raw = cargar_ejemplos_jsonl(args.dataset)
    train_ds = Dataset.from_list(
        [{"text": format_qwen3_chatml(r["messages"], tools=tools, include_tools_in_system=bool(tools))} for r in train_raw]
    )

    val_ds = None
    val_count = 0
    if args.val_dataset and args.val_dataset.is_file():
        val_raw = cargar_ejemplos_jsonl(args.val_dataset)
        val_count = len(val_raw)
        val_ds = Dataset.from_list(
            [{"text": format_qwen3_chatml(r["messages"], tools=tools, include_tools_in_system=bool(tools))} for r in val_raw]
        )

    model, tokenizer = _load_model(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        finetune_vision=args.finetune_vision,
        use_rslora=args.use_rslora,
    )
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)

    bf16_ok = torch_mod.cuda.is_bf16_supported()
    has_val = val_ds is not None
    sft_cfg = SFTConfig(
        **_build_compatible_kwargs(
            SFTConfig,
            {
                "output_dir": str(args.output_dir),
                "dataset_text_field": "text",
                "max_seq_length": args.max_seq_len,
                "per_device_train_batch_size": args.batch_size,
                "per_device_eval_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "warmup_ratio": 0.08,
                "num_train_epochs": args.epochs,
                "learning_rate": args.lr,
                "fp16": not bf16_ok,
                "bf16": bf16_ok,
                "logging_steps": 1,
                "optim": "adamw_8bit",
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "lr_scheduler_type": "cosine",
                "eval_strategy": "epoch" if has_val else "no",
                "save_strategy": "epoch" if has_val else "no",
                "load_best_model_at_end": has_val,
                "metric_for_best_model": "eval_loss" if has_val else None,
                "seed": 42,
                "report_to": "none",
            },
        )
    )

    callbacks = [EarlyStoppingCallback(early_stopping_patience=2)] if has_val else []
    trainer = SFTTrainer(
        **_build_compatible_kwargs(
            SFTTrainer,
            {
                "model": model,
                "processing_class": text_tokenizer,
                "train_dataset": train_ds,
                "eval_dataset": val_ds,
                "args": sft_cfg,
                "callbacks": callbacks,
            },
        )
    )

    # Enmascaramiento de pérdida: entrena solo sobre respuestas y <tool_call> del asistente
    if not args.full_loss:
        try:
            from unsloth.chat_templates import train_on_responses_only

            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )
            print("[OK] Assistant-only loss masking activado.")
        except Exception as exc:
            print(f"[AVISO] No se pudo activar train_on_responses_only ({exc}); continuando con full loss.")

    print(
        f"Iniciando SFT ({len(train_ds)} train, {val_count} val, preset={args.preset}, "
        f"model={args.model_size}, r={args.lora_r}, rslora={args.use_rslora})..."
    )
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    _save_manifest_and_runtime_config(args, len(train_ds), val_count, torch_mod)
    _maybe_export_gguf(model, tokenizer, args)


def _run_vision_sft(args: argparse.Namespace, torch_mod: Any) -> None:
    from PIL import Image
    from trl import SFTConfig, SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    rows = cargar_ejemplos_jsonl(args.dataset)
    converted: list[dict[str, Any]] = []
    for row in rows:
        img_path = row.get("image_path")
        if not img_path or not Path(img_path).is_file():
            continue
        image = Image.open(img_path).convert("RGB")
        msgs = []
        img_attached = False
        for m in row.get("messages") or []:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "user" and not img_attached:
                msgs.append({"role": role, "content": [{"type": "image", "image": image}, {"type": "text", "text": content}]})
                img_attached = True
            else:
                msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
        converted.append({"messages": msgs})

    if not converted:
        raise ValueError("No se encontraron ejemplos multimodales válidos con image_path existente.")

    model, tokenizer = _load_model(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        finetune_vision=True,
        use_rslora=args.use_rslora,
    )
    bf16_ok = torch_mod.cuda.is_bf16_supported()
    sft_cfg = SFTConfig(
        **_build_compatible_kwargs(
            SFTConfig,
            {
                "output_dir": str(args.output_dir),
                "max_seq_length": args.max_seq_len,
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "num_train_epochs": args.epochs,
                "learning_rate": args.lr,
                "fp16": not bf16_ok,
                "bf16": bf16_ok,
                "optim": "adamw_8bit",
                "max_grad_norm": 1.0,
                "remove_unused_columns": False,
                "dataset_kwargs": {"skip_prepare_dataset": True},
                "report_to": "none",
            },
        )
    )
    trainer = SFTTrainer(
        **_build_compatible_kwargs(
            SFTTrainer,
            {
                "model": model,
                "processing_class": tokenizer,
                "data_collator": UnslothVisionDataCollator(model, tokenizer),
                "train_dataset": converted,
                "args": sft_cfg,
            },
        )
    )
    print(
        f"Iniciando Vision SFT ({len(converted)} ejemplos multimodales, "
        f"preset={args.preset}, model={args.model_size}, rslora={args.use_rslora})..."
    )
    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    _save_manifest_and_runtime_config(args, len(converted), 0, torch_mod)
    _maybe_export_gguf(model, tokenizer, args)


def _run_dpo(args: argparse.Namespace, torch_mod: Any) -> None:
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    rows = cargar_ejemplos_jsonl(args.dataset)
    formatted = []
    for row in rows:
        prompt_msgs = row.get("prompt") or []
        chosen_msgs = row.get("chosen") or []
        rejected_msgs = row.get("rejected") or []
        prompt_txt = format_qwen3_chatml(prompt_msgs, include_tools_in_system=False) + "<|im_start|>assistant\n"
        chosen_txt = (chosen_msgs[0].get("content", "") if chosen_msgs else "") + "<|im_end|>"
        rejected_txt = (rejected_msgs[0].get("content", "") if rejected_msgs else "") + "<|im_end|>"
        if chosen_txt.strip() and rejected_txt.strip():
            formatted.append({"prompt": prompt_txt, "chosen": chosen_txt, "rejected": rejected_txt})

    if not formatted:
        raise ValueError("El dataset DPO no contiene pares válidos (prompt/chosen/rejected).")

    model_src = str(args.adapter_dir) if args.adapter_dir and args.adapter_dir.is_dir() else args.base_model
    model, tokenizer = _load_model(
        model_name=model_src,
        max_seq_length=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        finetune_vision=False,
        use_rslora=args.use_rslora,
    )
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    bf16_ok = torch_mod.cuda.is_bf16_supported()
    dpo_cfg = DPOConfig(
        **_build_compatible_kwargs(
            DPOConfig,
            {
                "output_dir": str(args.output_dir),
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "num_train_epochs": args.epochs,
                "learning_rate": args.lr,
                "beta": args.beta,
                "fp16": not bf16_ok,
                "bf16": bf16_ok,
                "optim": "adamw_8bit",
                "max_length": args.max_seq_len,
                "max_prompt_length": max(256, args.max_seq_len // 2),
                "logging_steps": 1,
                "report_to": "none",
            },
        )
    )
    trainer = DPOTrainer(
        **_build_compatible_kwargs(
            DPOTrainer,
            {
                "model": model,
                "ref_model": None,
                "processing_class": text_tokenizer,
                "train_dataset": Dataset.from_list(formatted),
                "args": dpo_cfg,
            },
        )
    )
    print(
        f"Iniciando DPO ({len(formatted)} pares, beta={args.beta}, "
        f"preset={args.preset}, model={args.model_size}, rslora={args.use_rslora})..."
    )
    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    _save_manifest_and_runtime_config(args, len(formatted), 0, torch_mod)
    _maybe_export_gguf(model, tokenizer, args)


def _maybe_export_gguf(model: Any, tokenizer: Any, args: argparse.Namespace) -> None:
    if not args.export_gguf:
        return
    base_dir = Path(args.output_dir)
    print(f"Exportando modelo fusionado a GGUF ({args.quant}) desde {base_dir}...")
    # Unsloth suele añadir `_gguf` automáticamente; evitamos duplicarlo como `_gguf_gguf`.
    model.save_pretrained_gguf(str(base_dir), tokenizer, quantization_method=args.quant)

    candidates = [
        Path(f"{base_dir}_gguf"),
        Path(f"{base_dir}_gguf_gguf"),
        base_dir,
    ]
    export_dir = next((d for d in candidates if d.is_dir() and list(d.glob("*.gguf"))), Path(f"{base_dir}_gguf"))
    gguf_files = sorted(export_dir.glob("*.gguf")) if export_dir.is_dir() else []
    mmproj_file = next((p for p in gguf_files if "mmproj" in p.name.lower()), None)
    main_gguf = next((p for p in gguf_files if "mmproj" not in p.name.lower()), None)

    export_dir.mkdir(parents=True, exist_ok=True)
    if main_gguf is not None:
        rt_cfg = render_runtime_config(
            gguf_filename=f"./{main_gguf.name}",
            mmproj_filename=f"./{mmproj_file.name}" if mmproj_file else None,
            num_ctx=8192,
            temperature=0.25,
            quant=args.quant,
            model_size=args.model_size,
        )
        (export_dir / "runtime_config.json").write_text(
            json.dumps(rt_cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        rt_src = args.output_dir / "runtime_config.json"
        if rt_src.is_file():
            (export_dir / "runtime_config.json").write_text(rt_src.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"Exportación completada en {export_dir}.")
    if main_gguf:
        print(f"  Modelo GGUF  : {main_gguf.name}")
    if mmproj_file:
        print(f"  Visión mmproj: {mmproj_file.name}")

    if args.copy_to_drive_dir:
        drive_dir = Path(args.copy_to_drive_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for gfile in gguf_files:
            shutil.copy2(gfile, drive_dir / gfile.name)
            copied.append(gfile.name)
        rt_out = export_dir / "runtime_config.json"
        if rt_out.is_file():
            shutil.copy2(rt_out, drive_dir / "runtime_config.json")
            copied.append("runtime_config.json")
        manifest_out = args.output_dir / "training_manifest.json"
        if manifest_out.is_file():
            shutil.copy2(manifest_out, drive_dir / "training_manifest.json")
            copied.append("training_manifest.json")
        print(f"[Drive] Artefactos respaldados en {drive_dir}: {', '.join(copied)}")

    print("Copia los .gguf a jasper_local/models/ y ejecuta: python setup_runtime.py && python main.py")


def resolve_training_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    explicit_flags = _extract_explicit_flags(raw_argv)

    parser = argparse.ArgumentParser(description="Fine-tuning QLoRA/Vision/DPO v2 para J.A.S.P.E.R.")
    parser.add_argument("--mode", choices=["sft", "vision-sft", "dpo"], default="sft")
    parser.add_argument("--preset", choices=["custom", "auto", "t4", "l4", "a100"], default="custom")
    parser.add_argument("--model-size", choices=["8b", "4b"], default="8b")
    parser.add_argument("--dataset", type=Path, default=Path("dataset_train.jsonl"))
    parser.add_argument("--val-dataset", type=Path, default=Path("dataset_val.jsonl"))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Adaptador SFT previo para DPO.")
    parser.add_argument("--output-dir", type=Path, default=Path("jasper_lora_out"))
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--use-rslora", dest="use_rslora", action="store_true", help="Activa rsLoRA (defecto).")
    parser.add_argument("--no-rslora", dest="use_rslora", action="store_false", help="Desactiva rsLoRA.")
    parser.set_defaults(use_rslora=True)
    parser.add_argument("--beta", type=float, default=0.1, help="Beta para DPO.")
    parser.add_argument("--quant", type=str, default="q4_k_m")
    parser.add_argument("--copy-to-drive-dir", type=Path, default=None, help="Carpeta Google Drive para respaldar GGUF/runtime_config.json.")
    parser.add_argument("--full-loss", action="store_true", help="Desactiva assistant-only loss masking.")
    parser.add_argument("--no-tools-in-prompt", action="store_true", help="No inyecta bloque <tools> en system.")
    parser.add_argument("--finetune-vision", action="store_true", help="Descongela capas visuales en SFT.")
    parser.add_argument("--export-gguf", action="store_true")
    args = parser.parse_args(raw_argv)

    if "--base-model" not in explicit_flags:
        args.base_model = MODEL_PRESETS[args.model_size]

    args._explicit_flags = explicit_flags
    if args.preset in GPU_PRESETS:
        apply_gpu_preset(args, args.preset, explicit_flags)
    return args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return resolve_training_args(argv)


def entrenar(args: argparse.Namespace) -> None:
    # Importar unsloth ANTES que torch/transformers/trl/peft para aplicar sus optimizaciones.
    try:
        import unsloth  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Falta Unsloth o alguna dependencia (ej. unsloth_zoo). "
            "Instala en Colab con: pip install -q unsloth unsloth_zoo"
        ) from exc

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó GPU CUDA. Ejecuta train_qlora.py en Google Colab (GPU T4/L4/A100) o GPU NVIDIA local."
        )

    if args.preset == "auto":
        props = torch.cuda.get_device_properties(0)
        vram_gb = float(props.total_memory) / (1024**3)
        gpu_name = torch.cuda.get_device_name(0)
        detected = detect_gpu_preset(vram_gb, gpu_name)
        apply_gpu_preset(args, detected, getattr(args, "_explicit_flags", set()))
        args.preset = detected
        print(f"[Preset] GPU detectada: {gpu_name} ({vram_gb:.1f} GB VRAM) -> preset '{detected}'.")

    if args.mode == "sft":
        _run_sft(args, torch)
    elif args.mode == "vision-sft":
        _run_vision_sft(args, torch)
    elif args.mode == "dpo":
        _run_dpo(args, torch)


if __name__ == "__main__":
    entrenar(parse_args())
