"""
Entrenamiento QLoRA eficiente (4-bit, r=16, lora_alpha=16) sobre Qwen3-VL-8B-Instruct
con Unsloth + exportación directa a GGUF cuantizado (q4_k_m) para Ollama.

Diseñado para ejecutarse en:
  - Google Colab con GPU gratuita T4 (16 GB VRAM)
  - GPU local NVIDIA con >= 12 GB VRAM

Instalación en Colab:
  pip install --no-deps unsloth "trl<0.15.0" peft accelerate bitsandbytes datasets

Uso:
  python train_qlora.py --dataset dataset_final.jsonl --output-dir ./jasper_lora_out --export-gguf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer


DEFAULT_BASE_MODEL = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"


def cargar_ejemplos_jsonl(ruta: Path) -> list[dict[str, Any]]:
    if not ruta.is_file():
        raise FileNotFoundError(f"Dataset no encontrado: {ruta}")
    filas: list[dict[str, Any]] = []
    with ruta.open("r", encoding="utf-8") as fh:
        for linea in fh:
            linea = linea.strip()
            if linea:
                filas.append(json.loads(linea))
    if not filas:
        raise ValueError("El archivo dataset_final.jsonl está vacío.")
    return filas


def formatear_chatml_qwen(messages: list[dict[str, Any]]) -> str:
    """
    Convierte una conversación con roles system/user/assistant/tool y tool_calls
    a formato ChatML compatible con Qwen3 y Ollama.
    """
    bloques: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []

        if role == "assistant" and tool_calls:
            partes: list[str] = []
            if content:
                partes.append(content)
            for call in tool_calls:
                fn = call.get("function", {})
                payload = json.dumps(
                    {"name": fn.get("name", ""), "arguments": fn.get("arguments", {})},
                    ensure_ascii=False,
                )
                partes.append(f"<tool_call>\n{payload}\n</tool_call>")
            cuerpo = "\n".join(partes)
            bloques.append(f"<|im_start|>assistant\n{cuerpo}<|im_end|>")
        elif role == "tool":
            nombre = msg.get("name") or msg.get("tool_name") or "tool"
            cuerpo = f"<tool_response>\n{{\"name\": \"{nombre}\", \"result\": {json.dumps(content, ensure_ascii=False)}}}\n</tool_response>"
            bloques.append(f"<|im_start|>user\n{cuerpo}<|im_end|>")
        else:
            bloques.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    return "\n".join(bloques) + "\n"


def cargar_modelo_unsloth(model_name: str, max_seq_length: int):
    """Carga Qwen3-VL-8B en 4-bit vía FastVisionModel (fallback a FastLanguageModel)."""
    try:
        from unsloth import FastVisionModel

        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            random_state=42,
        )
        return model, tokenizer, "vision"
    except Exception as exc:
        print(f"[INFO] FastVisionModel no disponible ({exc}); usando FastLanguageModel...")
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
        return model, tokenizer, "language"


def entrenar(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No se detectó GPU CUDA. Ejecuta train_qlora.py en Google Colab (GPU T4) o en una GPU NVIDIA."
        )

    ejemplos = cargar_ejemplos_jsonl(args.dataset)
    textos = [{"text": formatear_chatml_qwen(ej["messages"])} for ej in ejemplos]
    dataset = Dataset.from_list(textos)
    print(f"Dataset cargado: {len(dataset)} conversaciones formateadas en ChatML.")

    model, tokenizer, loader_kind = cargar_modelo_unsloth(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
    )
    print(f"Modelo base cargado en 4-bit ({loader_kind}) con LoRA r=16, alpha=16.")

    bf16_ok = torch.cuda.is_bf16_supported()
    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=5,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=not bf16_ok,
        bf16=bf16_ok,
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=sft_config,
    )

    print("Iniciando entrenamiento QLoRA...")
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Adaptador LoRA guardado en: {args.output_dir}")

    if args.export_gguf:
        gguf_dir = Path(f"{args.output_dir}_gguf")
        print(f"Exportando modelo fusionado a GGUF ({args.quant}) en {gguf_dir}...")
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=args.quant,
        )
        print(
            f"Exportación GGUF completada. Descarga el archivo *{args.quant}.gguf a "
            "jasper_local/training/ y ejecútalo con `ollama create jasper-qwen3-vl -f Modelfile`."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tuning QLoRA (Unsloth) para J.A.S.P.E.R. sobre Qwen3-VL-8B"
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset_final.jsonl"))
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("jasper_lora_out"))
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--quant", type=str, default="q4_k_m")
    parser.add_argument(
        "--export-gguf",
        action="store_true",
        help="Fusiona y exporta el modelo directamente a GGUF cuantizado para Ollama.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    entrenar(parse_args())
