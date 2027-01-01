# J.A.S.P.E.R. Local v2 (`jasper_local/`)

Núcleo unificado de agente autónomo multimodal local **100% libre de Ollama**: ejecuta directamente **GGUF + `mmproj`** con **`llama.cpp` (`llama-server` auto-gestionado)**, **FastAPI + WebSocket/SSE**, **SQLite WAL + FTS5 + RAG de `workspace/`**, **PolicyEngine**, **ProactiveDaemon**, **MCP stdio**, voz con *barge-in* y pipeline **QLoRA + rsLoRA + DPO v2**.

## Estructura
```text
jasper_local/
├── main.py                      # Punto de entrada: --modo texto|voz|handsfree|web (+ /profundo)
├── setup_runtime.py             # Descarga llama-server oficial (cpu|cuda|vulkan|metal) en bin/
├── config.py                    # Pydantic v2 + SYSTEM_PROMPT canónico + contexto runtime (reloj/SO/workspace)
├── bin/                         # Binario llama-server local (ignorado en git)
├── models/                      # Archivos .gguf y mmproj-*.gguf locales (ignorado en git)
├── core/
│   ├── brain.py                 # Motor agéntico único, warm-up, auto-corrección y episodios automáticos
│   ├── llm_client.py            # Cliente HTTP stdlib OpenAI-compatible (SSE, tools, visión, <think>)
│   ├── llama_runtime.py         # LlamaServerManager: autodescubrimiento GGUF/mmproj y ciclo de vida
│   ├── memory.py                # SQLite WAL (SCHEMA_VERSION=5): facts (decay/pin/TTL/dedup), episodes_fts, tasks, agenda, RAG
│   ├── policy.py                # PolicyEngine y ConfirmationGate desacoplados
│   ├── events.py                # EventBus thread-safe (sync + asyncio)
│   └── logging_utils.py         # Logging estructurado y TurnMetrics
├── tools/
│   ├── registry.py              # ToolSpec y ToolRegistry (24 herramientas + selección smart/all compacta)
│   ├── workspace_tools.py       # Confinamiento, parcheo, búsqueda, consultar_proyecto (RAG FTS5), Docker sandbox
│   ├── system_tools.py          # Telemetría multiplataforma, procesos, diagnostico_red, GUI [0..1000]
│   ├── engineering_tools.py     # Git + comandos con allowlist (shell=False)
│   ├── memory_tools.py          # Memoria semántica (fijar/TTL) + episodios y recordatorios relativos
│   ├── life_tools.py            # Correo IMAP/SMTP, tareas, agenda/.ics y Home Assistant LAN (stdlib)
│   └── mcp_client.py            # Cliente MCP JSON-RPC 2.0 sobre stdio
├── daemon/
│   └── proactive.py             # Vigilancia CPU/RAM/disco, recordatorios y log watcher
├── api/
│   └── server.py                # Backend unificado FastAPI + WebSocket/SSE (/api/health, /api/llm/models)
├── modules/
│   ├── vision.py                # Captura mss + metadatos + coord_space 0..1000
│   ├── voice.py                 # faster-whisper + DSP JARVIS + earcons + wake-word fonético + presencia
│   └── tools_windows.py         # Capa de compatibilidad
├── training/
│   ├── prompt_format.py         # ChatML + <tools> + render_runtime_config()
│   ├── pii_redactor.py          # Redacción automática de secretos/PII consciente de tool_calls
│   ├── seed_data/               # Paquete modular (agent_scenarios, safety_and_reasoning, life_scenarios, dpo_pairs)
│   ├── generate_synthetic_dataset.py # Validación estricta (24/24 tools, args, 0 muletillas, 0 duplicados)
│   ├── seed_dataset.jsonl       # 631 ejemplos SFT únicos (400 tool_calls, 231 replay/seguridad/voz)
│   ├── dpo_seed.jsonl           # 120 pares DPO contrastivos únicos
│   ├── dataset_builder.py       # Split estratificado + filtro errores + --ingest-episodes + balance replay
│   ├── train_qlora.py           # rsLoRA, presets auto/t4/l4/a100, --model-size 8b|4b, Drive backup
│   ├── jasper_qlora_colab.ipynb # Notebook Google Colab v2 sin Ollama
│   ├── evaluate_model.py        # Benchmark automático v3 sobre llama-server (warm-up, smart, voice/persona, by_category)
│   └── evaluation_cases.jsonl   # 86 casos regresivos (cobertura 24×3)
└── tests/                       # Suite unittest completa (runtime llama.cpp, life/home, core, daemon, API, training)
```

## Comandos principales
```bash
python3 setup_runtime.py --check
python3 -m compileall -q .
python3 -m unittest discover -s tests -v
python3 training/dataset_builder.py
```
