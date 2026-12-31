# J.A.S.P.E.R. Local v2 (`jasper_local/`)

Núcleo unificado de agente autónomo multimodal local con **modelo único (`JASPER_MODEL`)**, **FastAPI + WebSocket/SSE**, **SQLite WAL + FTS5/embeddings + RAG de `workspace/`**, **PolicyEngine**, **ProactiveDaemon**, **MCP stdio**, voz con *barge-in* y pipeline **QLoRA + rsLoRA + Vision SFT + DPO v2**.

## Estructura
```text
jasper_local/
├── main.py                      # Punto de entrada: --modo texto|voz|handsfree|web (+ /profundo)
├── config.py                    # Pydantic v2 + SYSTEM_PROMPT canónico + contexto runtime (reloj/SO/workspace)
├── core/
│   ├── brain.py                 # Motor agéntico único, warm-up, auto-corrección, episodios automáticos y poda tool-safe
│   ├── memory.py                # SQLite WAL (SCHEMA_VERSION=3): sesiones, FTS5/embeddings, workspace_chunks_fts, auditoría, alertas
│   ├── policy.py                # PolicyEngine y ConfirmationGate desacoplados
│   ├── ollama_client.py         # Cliente HTTP stdlib NDJSON + warmup_model() + ThinkTagSplitter
│   ├── events.py                # EventBus thread-safe (sync + asyncio)
│   └── logging_utils.py         # Logging estructurado y TurnMetrics
├── tools/
│   ├── registry.py              # ToolSpec y ToolRegistry (20 herramientas + selección smart/all compacta)
│   ├── workspace_tools.py       # Confinamiento, parcheo, búsqueda, consultar_proyecto (RAG FTS5), sintaxis, Docker sandbox
│   ├── system_tools.py          # Telemetría multiplataforma, procesos, diagnostico_red, GUI [0..1000]
│   ├── engineering_tools.py     # Git + comandos con allowlist (shell=False)
│   ├── memory_tools.py          # Memoria semántica y recordatorios relativos (en_minutos / ISO UTC)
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
│   ├── prompt_format.py         # ChatML + <tools> + render_modelfile() dual FROM (GGUF + mmproj)
│   ├── pii_redactor.py          # Redacción automática de secretos/PII
│   ├── seed_data/               # Paquete modular (agent_scenarios, safety_and_reasoning, dpo_pairs)
│   ├── generate_synthetic_dataset.py # Validación estricta (20/20 tools, args, 0 muletillas, 0 duplicados)
│   ├── seed_dataset.jsonl       # 527 ejemplos SFT únicos (318 tool_calls, 209 replay/seguridad/voz)
│   ├── dpo_seed.jsonl           # 100 pares DPO contrastivos únicos
│   ├── dataset_builder.py       # Split estratificado train/val + DPO dedup/filtro + vision + --review
│   ├── train_qlora.py           # rsLoRA, presets auto/t4/l4/a100, --model-size 8b|4b, Drive backup
│   ├── jasper_qlora_colab.ipynb # Notebook Google Colab v2 con config única y respaldo en Drive
│   ├── Modelfile.template       # Plantilla alineada con prompt_format.py
│   ├── evaluate_ollama.py       # Benchmark automático v3 (warm-up, smart tools, by_category)
│   └── evaluation_cases.jsonl   # 30 casos regresivos
└── tests/                       # Suite unittest completa (core, daemon, API, training)
```

## Ejecución de tests
```bash
python3 -m compileall -q .
python3 -m unittest discover -s tests -v
python3 training/dataset_builder.py
```
