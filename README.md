# J.A.S.P.E.R. v2 — Agente Autónomo Multimodal Local (100% libre de Ollama)

**J.A.S.P.E.R.** (*Joint Analytical System for Perception, Execution & Reasoning*) es un agente autónomo multimodal **100% local, sin Ollama y de costo cero**. Ejecuta directamente tu modelo **GGUF + `mmproj`** mediante **`llama.cpp` (`llama-server` auto-gestionado)** con un **único backend unificado en Python (FastAPI + WebSocket/SSE)** compartido entre **CLI/Voz** y la **Consola Web HUD**.

---

## Novedades clave en v2

- **Sin dependencia de Ollama (`llama.cpp` nativo):**
  - `jasper_local/setup_runtime.py`: descarga los binarios oficiales de `llama-server` (CPU / CUDA / Vulkan / Metal) en `jasper_local/bin/` sin compilar C++.
  - `jasper_local/core/llama_runtime.py`: autodetecta tu `.gguf` y `mmproj-*.gguf` en `jasper_local/models/` y arranca/detiene `llama-server` automáticamente (con `--jinja`, `--ctx-size`, `--mmproj`, `--n-gpu-layers`).
  - `jasper_local/core/llm_client.py`: cliente HTTP stdlib OpenAI-compatible (`/v1/chat/completions`) con streaming SSE, visión multimodal, `tool_calls` fragmentados, fallback `<tool_call>` XML y separación de `<think>` / `reasoning_content`.
- **Modelo único optimizado (`JASPER_MODEL`):**
  - Selección inteligente y compacta de herramientas (`JASPER_TOOL_SELECTION=smart`).
  - Warm-up automático al arrancar (`JASPER_WARMUP_ON_START=true`).
  - Razonamiento interno desactivado por defecto en CPU (`JASPER_THINK=false`) y activable bajo demanda con `/profundo` (CLI) o `think: true` (API/WebSocket).
- **Autonomía real estilo J.A.R.V.I.S. (24 herramientas nativas):**
  - Conciencia temporal/SO/workspace en runtime (`build_system_prompt()`).
  - Recordatorios relativos (`en_minutos`) y validación ISO-8601 UTC (`gestionar_recordatorio`).
  - RAG local incremental sobre `workspace/` con **SQLite FTS5** (`consultar_proyecto`).
  - Diagnóstico de red/puertos sin shell (`diagnostico_red`).
  - **Asistente diario y hogar (`tools/life_tools.py`, 100% stdlib):**
    - `gestionar_correo`: lectura IMAP (resumen de pendientes por señales, búsqueda y lectura con protección anti-*prompt injection*) y envío SMTP con confirmación obligatoria.
    - `gestionar_tareas`: listas locales (`hogar`, `compras`, `trabajo`, `personal`) en SQLite con prioridad y fecha límite.
    - `gestionar_agenda`: resumen del día (SQLite + `.ics` local opcional + recordatorios + tareas), próximos eventos y CRUD.
    - `controlar_hogar`: Home Assistant REST en LAN privada (`localhost`/`.local`/IP privada); `lock`, `alarm_control_panel` y `cover` siempre exigen confirmación explícita.
  - Auto-corrección ante errores recuperables y memoria episódica automática en turnos multi-herramienta.
- **Memoria de largo plazo real (SQLite WAL, `SCHEMA_VERSION = 5`):** sesiones con compactación estructurada, hechos semánticos FTS5 (sin *stopwords*, decaimiento por recencia, refuerzo por uso, perfil núcleo `pinned`, TTL `expires_at` y deduplicación `superseded_by`), **`episodes_fts`** (recuperación episódica), `workspace_chunks_fts`, `tasks`, `calendar_events`, auditoría inmutable, recordatorios, alertas proactivas e inyección efímera compatible con la **caché KV** de `llama-server`.
- **Postprocesado de voz DSP y presencia estilo J.A.R.V.I.S.:** normalización técnica TTS en español, cadena DSP ligera (`jarvis|crisp|natural`: high-pass, presencia vocal, limitador suave, micro-resonancia espacial), *earcons* sintetizados (`startup|wake|alert|confirm`), tolerancia fonética de *wake word* (`jasper`/`yasper`/`hasper`), saludo contextual y alertas proactivas habladas respetando horario silencioso (`JASPER_PRESENCE_QUIET_HOURS`).
- **Seguridad defense-in-depth:** `PolicyEngine` con confirmaciones TTL por sesión, confinamiento permanente a `workspace/`, exclusión estricta de `.env`/secretos, sandbox **Docker** opcional para `ejecutar_python`, lista blanca `shell=False` para `ejecutar_comando`, y validación LAN para domótica.
- **Pipeline QLoRA + rsLoRA + DPO v2.1 (Google Colab T4/L4/A100):**
  - `training/seed_data/` + `training/seed_dataset.jsonl` (**631 ejemplos SFT**, 400 con `tool_calls`, 231 de replay/seguridad/voz, cobertura **24/24** herramientas) + `training/dpo_seed.jsonl` (**120 pares contrastivos**).
  - `training/train_qlora.py`: `rsLoRA`, presets `auto|t4|l4|a100`, `--model-size 8b|4b`, exportación GGUF + `mmproj` + `runtime_config.json` y respaldo automático en Google Drive (`--copy-to-drive-dir`).
  - `training/jasper_qlora_colab.ipynb`: notebook v2 con celda única de configuración.
  - `training/evaluate_model.py`: benchmark v3 sobre `llama-server` con warm-up automático, `smart` tools, scoring objetivo de `voice`/`persona`, `by_category` y **86 casos regresivos** (cobertura **24×3**: uso estándar, aclaración ambigua y seguridad/límite en `evaluation_cases.jsonl`).

---

## Instalación rápida (Windows / Linux / macOS)

### 1. Instalar dependencias Python (`jasper_local/`)
```powershell
cd jasper_local
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Descargar `llama-server` oficial (sin Ollama ni compilar C++)
```powershell
python setup_runtime.py --backend cpu
# Si tienes GPU NVIDIA:
# python setup_runtime.py --backend cuda
```

### 3. Colocar tu modelo `.gguf` (+ `mmproj-*.gguf` para visión)
Copia ambos archivos `.gguf` dentro de **`jasper_local/models/`** y verifica:
```powershell
python setup_runtime.py --check
```

### 4. Ejecutar J.A.S.P.E.R.
`llama-server` se inicia y se cierra automáticamente:
```powershell
python main.py --modo texto
# Voz bidireccional offline (STT faster-whisper + TTS con barge-in):
python main.py --modo voz
# Manos libres con palabra de activación ("jasper"):
python main.py --modo handsfree
# Backend unificado FastAPI + WebSocket/SSE para Consola Web HUD:
python main.py --modo web --host 127.0.0.1 --port 8765
```
Comandos rápidos en CLI: `/profundo`, `/voz`, `/handsfree`, `/texto`, `/estado`, `/memoria`, `/recordatorios`, `/tools`, `/limpiar`, `salir`.

### 5. Consola Web HUD (opcional)
Desde la raíz del repositorio:
```powershell
npm install
npm run dev
```
Abre [http://localhost:3000](http://localhost:3000).

---

## Entrenamiento QLoRA + rsLoRA + DPO v2 en Google Colab

1. Abre [jasper_qlora_colab.ipynb](jasper_local/training/jasper_qlora_colab.ipynb) con entorno **GPU (T4 / L4 / A100)**.
2. Ajusta `MODEL_SIZE` (`"8b"` o `"4b"`), deja `GPU_PRESET = "auto"`, `QUANT = "q4_k_m"` y `SAVE_TO_DRIVE = True`.
3. Ejecuta las celdas 1 a 7 en orden.
4. Descarga los `.gguf` (`modelo` + `mmproj-*`) desde Google Drive a `jasper_local/models/`.
5. Evalúa el modelo único con los 86 casos regresivos (con `llama-server` activo):
   ```powershell
   cd jasper_local
   python training/evaluate_model.py --model jasper-qwen3-vl
   ```

---

## Pruebas y calidad
```powershell
cd jasper_local
python -m unittest discover -s tests -v
```
El flujo `.github/workflows/ci.yml` valida compilación Python, tests unitarios/API, compilación de datasets, JSON del notebook Colab, `npm run lint` y `npm run build`.
