# J.A.S.P.E.R. Local v2 (`jasper_local/`)

Núcleo unificado de agente autónomo multimodal local con **FastAPI + WebSocket/SSE**, **SQLite WAL + FTS5/embeddings**, **PolicyEngine**, **ProactiveDaemon**, **MCP stdio**, voz con *barge-in* y pipeline **QLoRA + Vision SFT + DPO**.

## Estructura
```text
jasper_local/
├── main.py                      # Punto de entrada: --modo texto|voz|handsfree|web
├── config.py                    # Pydantic v2 + SYSTEM_PROMPT canónico
├── core/
│   ├── brain.py                 # Motor agéntico streaming + poda tool-safe + loop detection
│   ├── memory.py                # SQLite WAL: sesiones, FTS5/embeddings, auditoría, alertas
│   ├── policy.py                # PolicyEngine y ConfirmationGate desacoplados
│   ├── ollama_client.py         # Cliente HTTP stdlib NDJSON + ThinkTagSplitter
│   ├── events.py                # EventBus thread-safe (sync + asyncio)
│   └── logging_utils.py         # Logging estructurado y TurnMetrics
├── tools/
│   ├── registry.py              # ToolSpec y ToolRegistry
│   ├── workspace_tools.py       # Confinamiento, parcheo, búsqueda, sintaxis, Docker sandbox
│   ├── system_tools.py          # Telemetría multiplataforma, procesos, GUI [0..1000]
│   ├── engineering_tools.py     # Git + comandos con allowlist (shell=False)
│   ├── memory_tools.py          # Memoria semántica y recordatorios
│   └── mcp_client.py            # Cliente MCP JSON-RPC 2.0 sobre stdio
├── daemon/
│   └── proactive.py             # Vigilancia CPU/RAM/disco, recordatorios y log watcher
├── api/
│   └── server.py                # Backend unificado FastAPI + WebSocket/SSE
├── modules/
│   ├── vision.py                # Captura mss + metadatos + coord_space 0..1000
│   ├── voice.py                 # faster-whisper + calibración adaptativa + SpeechQueue
│   └── tools_windows.py         # Capa de compatibilidad
├── training/
│   ├── prompt_format.py         # ChatML + <tools> + render_modelfile()
│   ├── pii_redactor.py          # Redacción automática de secretos/PII
│   ├── generate_synthetic_dataset.py
│   ├── seed_dataset.jsonl       # 118 ejemplos SFT validados contra ToolRegistry
│   ├── dpo_seed.jsonl           # 20 pares DPO contrastivos
│   ├── dataset_builder.py       # Split estratificado train/val + DPO + vision + --review
│   ├── train_qlora.py           # Modos sft, vision-sft y dpo (Unsloth)
│   ├── jasper_qlora_colab.ipynb # Notebook Google Colab T4/L4
│   ├── Modelfile.template       # Plantilla alineada con prompt_format.py
│   ├── evaluate_ollama.py       # Benchmark automático v2 (20 casos)
│   └── evaluation_cases.jsonl
└── tests/                       # Suite unittest completa (core, daemon, API, training)
```

## Ejecución de tests
```bash
python3 -m compileall -q .
python3 -m unittest discover -s tests -v
python3 training/dataset_builder.py
```
