# J.A.S.P.E.R. v2 — Agente Autónomo Multimodal Local (Estilo J.A.R.V.I.S.)

**J.A.S.P.E.R.** (*Joint Analytical System for Perception, Execution & Reasoning*) es un agente autónomo multimodal **100% local y de costo cero**, impulsado por **un único modelo (`jasper-qwen3-vl` / `qwen3-vl:8b` o `4b`)** en **Ollama**, con un **único backend unificado en Python (FastAPI + WebSocket/SSE)** que comparte memoria, herramientas, política de seguridad y vigilancia proactiva entre el **CLI/Voz** y la **Consola Web HUD**.

---

## Novedades clave en v2

- **Arquitectura unificada (Single Source of Truth):** FastAPI (`jasper_local/api/server.py`) centraliza chat streaming (SSE/WebSocket), memoria, auditoría, alertas y entrenamiento.
- **Modelo único optimizado (`JASPER_MODEL`):** sin intercambios de múltiples modelos en RAM.
  - Selección inteligente y compacta de herramientas (`JASPER_TOOL_SELECTION=smart`) para reducir tokens de prefill.
  - Precarga silenciosa al arrancar (`JASPER_WARMUP_ON_START=true`).
  - Razonamiento interno desactivado por defecto en CPU (`JASPER_THINK=false`) y activable bajo demanda con `/profundo` (CLI) o `think: true` (API/WebSocket).
  - Límite de salida configurable (`JASPER_NUM_PREDICT=1024`).
- **Autonomía real estilo J.A.R.V.I.S. (20 herramientas nativas):**
  - **Conciencia temporal y de entorno:** `build_system_prompt()` inyecta fecha/hora local+UTC, día en español, sistema operativo y workspace activo sin alterar el `SYSTEM_PROMPT` canónico de entrenamiento.
  - **Recordatorios relativos:** `gestionar_recordatorio` soporta `en_minutos` (calculado en Python sobre UTC real) además de `fecha_iso` normalizado a UTC.
  - **RAG local incremental sobre `workspace/`:** `consultar_proyecto` indexa y busca fragmentos de código/documentación con **SQLite FTS5** (`SCHEMA_VERSION = 3`, sincronización incremental por `mtime` y fallback `LIKE`).
  - **Diagnóstico de red sin shell:** `diagnostico_red` verifica hostname/IPs locales, disponibilidad y latencia de Ollama, puertos en escucha y resolución DNS opcional.
  - **Auto-corrección y memoria episódica:** sugerencias internas ante errores recuperables (nunca ante bloqueos de seguridad) y registro automático de episodios tras turnos multi-herramienta exitosos.
- **Memoria jerárquica de 3 niveles (SQLite WAL):**
  1. Sesiones y resúmenes compactados (poda segura de pares `tool_call`/`tool`).
  2. Memoria semántica a largo plazo (`facts` con búsqueda híbrida **FTS5 + embeddings locales** de Ollama) + índice `workspace_chunks_fts`.
  3. Episodios, auditoría inmutable, recordatorios y alertas proactivas.
- **Vigilancia proactiva:** `ProactiveDaemon` vigila CPU/RAM/disco (histéresis de 2 muestras + cooldown), recordatorios vencidos y errores nuevos en `workspace/logs/*.log`.
- **Seguridad defense-in-depth:** `PolicyEngine` desacoplado con tokens TTL vinculados a sesión (sin `input()` bloqueante), confinamiento permanente a `workspace/` contra *path traversal* y *symlinks*, exclusión estricta de `.env`/secretos, sandbox **Docker** opcional para `ejecutar_python`, y lista blanca `shell=False` para `ejecutar_comando`.
- **Voz y visión mejoradas:** cola TTS por oración (`SpeechQueue`) con **barge-in**, calibración adaptativa de ruido, *wake word* opcional (`"jasper"`), y coordenadas GUI normalizadas `[0..1000]` → resolución real del monitor.
- **Extensibilidad MCP:** cliente JSON-RPC 2.0 sobre `stdio` (`mcp_servers.json`) para añadir servidores MCP locales.
- **Pipeline de entrenamiento QLoRA + rsLoRA + DPO v2 (Google Colab T4/L4/A100):**
  - `training/prompt_format.py`: ChatML + `<tools>` 100% alineado con `Modelfile` (dual `FROM` automático para `modelo` + `mmproj`).
  - `training/pii_redactor.py`: redacción automática de claves, tokens, emails y rutas personales.
  - `training/seed_data/` + `training/seed_dataset.jsonl` (**527 ejemplos SFT**, 318 con `tool_calls`, 209 de replay/seguridad/voz, cobertura **20/20** herramientas) + `training/dpo_seed.jsonl` (**100 pares contrastivos**).
  - `training/train_qlora.py`: **`rsLoRA` por defecto**, presets automáticos de GPU (`--preset auto|t4|l4|a100`), selector `--model-size 8b|4b`, *assistant-only loss masking*, split estratificado `train/val`, Early Stopping, modos `sft`/`vision-sft`/`dpo`, exportación GGUF + `mmproj` y respaldo automático en Google Drive (`--copy-to-drive-dir`).
  - `training/jasper_qlora_colab.ipynb`: notebook v2 con celda única de configuración y respaldo en Drive.
  - `training/evaluate_ollama.py`: evaluación v3 con warm-up automático, selección `smart`/`all`, desglose `by_category` y **30 casos regresivos** (`evaluation_cases.jsonl`).

---

## Instalación rápida

### 1. Descargar el modelo local en Ollama
```powershell
ollama pull qwen3-vl:8b
# Opcional para embeddings semánticos en memoria a largo plazo:
ollama pull nomic-embed-text
```

### 2. Instalar el motor Python (`jasper_local/`)
```powershell
cd jasper_local
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 3. Modos de ejecución
```powershell
# CLI en texto (con streaming y alertas proactivas)
python main.py --modo texto

# Voz bidireccional offline (STT faster-whisper + TTS por oración con barge-in)
python main.py --modo voz

# Manos libres con palabra de activación ("jasper")
python main.py --modo handsfree

# Servidor web unificado (FastAPI + WebSocket/SSE)
python main.py --modo web --host 127.0.0.1 --port 8765
```

Comandos rápidos dentro del CLI: `/profundo`, `/voz`, `/handsfree`, `/texto`, `/estado`, `/memoria`, `/recordatorios`, `/tools`, `/limpiar`, `salir`.

### 4. Consola Web HUD (opcional)
En otra terminal desde la raíz del repositorio:
```powershell
npm install
npm run dev
```
Abre [http://localhost:3000](http://localhost:3000). Vite redirige automáticamente `/api` y `/ws` al motor Python (`127.0.0.1:8765`). Si compilas con `npm run build`, FastAPI sirve `dist/` directamente desde `http://127.0.0.1:8765`.

---

## Entrenamiento QLoRA + rsLoRA + DPO v2 en Google Colab

1. **Compilar y validar datasets localmente (opcional):**
   ```powershell
   cd jasper_local
   python training/dataset_builder.py
   ```
   Genera `dataset_train.jsonl`, `dataset_val.jsonl`, `dataset_final.jsonl` y `dpo_dataset.jsonl` (y permite curar logs reales con `--review` o desde la pestaña **Entrenamiento QLoRA** de la Consola Web).

2. **Entrenar en Colab:** abre [jasper_qlora_colab.ipynb](jasper_local/training/jasper_qlora_colab.ipynb) con entorno **GPU (T4 / L4 / A100)**, ajusta `MODEL_SIZE` (`"8b"` o `"4b"`), `GPU_PRESET` (`"auto"`), `QUANT` (`"q4_k_m"`) y `SAVE_TO_DRIVE = True`, y ejecuta las celdas en orden (**SFT → DPO → exportación GGUF + `mmproj` → respaldo en Drive**).

3. **Importar y evaluar el modelo único en Ollama:**
   Descarga los archivos `.gguf` (`modelo` + `mmproj-*`) y `Modelfile` desde Google Drive a `jasper_local/training/` y ejecuta:
   ```powershell
   cd jasper_local\training
   ollama create jasper-qwen3-vl -f Modelfile
   cd ..
   python training/evaluate_ollama.py --model jasper-qwen3-vl
   ```
   La evaluación v3 realiza warm-up automático, usa selección `smart` de herramientas y valida los **30 casos regresivos**. Una vez validado, configura `JASPER_MODEL=jasper-qwen3-vl` en `jasper_local/.env`.

---

## Pruebas y calidad
```powershell
cd jasper_local
python -m unittest discover -s tests -v
```
El flujo `.github/workflows/ci.yml` ejecuta validación de compilación, tests unitarios/integración de API, compilación de datasets, validación JSON del notebook Colab, `npm run lint` y `npm run build`.
