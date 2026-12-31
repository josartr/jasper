# J.A.S.P.E.R. v2 — Agente Autónomo Multimodal Local (Estilo J.A.R.V.I.S.)

**J.A.S.P.E.R.** (*Joint Analytical System for Perception, Execution & Reasoning*) es un agente autónomo multimodal **100% local y de costo cero**, impulsado por **`qwen3-vl:8b`** en **Ollama**, con un **único backend unificado en Python (FastAPI + WebSocket/SSE)** que comparte exactamente la misma memoria, herramientas, política de seguridad y vigilancia proactiva entre el **CLI/Voz** y la **Consola Web HUD**.

---

## Novedades clave en v2

- **Arquitectura unificada (Single Source of Truth):** FastAPI (`jasper_local/api/server.py`) reemplaza la antigua lógica duplicada de Node.js/Express.
- **Memoria jerárquica de 3 niveles (SQLite WAL):**
  1. Sesiones y resúmenes compactados (poda segura de pares `tool_call`/`tool`).
  2. Memoria semántica a largo plazo (`facts` con búsqueda híbrida **FTS5 + embeddings locales** de Ollama).
  3. Episodios, auditoría inmutable, recordatorios y alertas proactivas.
- **Vigilancia proactiva estilo J.A.R.V.I.S.:** `ProactiveDaemon` vigila CPU/RAM/disco (histéresis de 2 muestras + cooldown), recordatorios vencidos y errores nuevos en `workspace/logs/*.log`.
- **Seguridad defense-in-depth:** `PolicyEngine` desacoplado con tokens TTL vinculados a sesión (sin `input()` bloqueante), confinamiento contra *path traversal* y *symlinks*, sandbox **Docker** opcional para `ejecutar_python`, y lista blanca `shell=False` para `ejecutar_comando`.
- **Voz y visión mejoradas:** cola TTS por oración (`SpeechQueue`) con **barge-in**, calibración adaptativa de ruido, *wake word* opcional (`"jasper"`), y coordenadas GUI normalizadas `[0..1000]` → resolución real del monitor.
- **Extensibilidad MCP:** cliente JSON-RPC 2.0 sobre `stdio` (`mcp_servers.json`) para añadir servidores MCP locales.
- **Entrenamiento QLoRA + DPO de nivel profesional (Google Colab T4/L4):**
  - `training/prompt_format.py`: ChatML + `<tools>` 100% alineado con `Modelfile`.
  - `training/pii_redactor.py`: redacción automática de claves, tokens, emails y rutas personales.
  - `training/seed_dataset.jsonl` (**118 ejemplos SFT**, 77 con `tool_calls`) + `training/dpo_seed.jsonl` (**20 pares contrastivos**).
  - `training/train_qlora.py`: *assistant-only loss masking*, split estratificado `train/val`, Early Stopping, modos `sft`, `vision-sft` y `dpo`, exportación GGUF + `Modelfile` automático.
  - `training/jasper_qlora_colab.ipynb`: notebook listo para ejecutar en Colab.
  - `training/evaluate_ollama.py`: benchmark automático con 20 casos (`tool_accuracy`, seguridad, anti-alucinación, muletillas, brevedad en voz, ms y tok/s).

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

Comandos rápidos dentro del CLI: `/voz`, `/handsfree`, `/texto`, `/estado`, `/memoria`, `/recordatorios`, `/tools`, `/limpiar`, `salir`.

### 4. Consola Web HUD (opcional)
En otra terminal desde la raíz del repositorio:
```powershell
npm install
npm run dev
```
Abre [http://localhost:3000](http://localhost:3000). Vite redirige automáticamente `/api` y `/ws` al motor Python (`127.0.0.1:8765`). Si compilas con `npm run build`, FastAPI sirve `dist/` directamente desde `http://127.0.0.1:8765`.

---

## Entrenamiento QLoRA + DPO en Google Colab

1. **Compilar y validar datasets localmente:**
   ```powershell
   cd jasper_local
   python training/dataset_builder.py
   ```
   Genera `dataset_train.jsonl`, `dataset_val.jsonl`, `dataset_final.jsonl` y `dpo_dataset.jsonl` (y permite curar logs reales con `--review` o desde la pestaña **Entrenamiento QLoRA** de la Consola Web).

2. **Entrenar en Colab:** abre [jasper_qlora_colab.ipynb](jasper_local/training/jasper_qlora_colab.ipynb) con entorno **T4 / L4 GPU**. Ejecuta las celdas de **SFT → DPO → exportación GGUF (`q4_k_m`)**.

3. **Importar y evaluar en Ollama:**
   ```powershell
   cd jasper_local\training
   ollama create jasper-qwen3-vl -f Modelfile
   cd ..
   python training/evaluate_ollama.py --model qwen3-vl:8b --compare-model jasper-qwen3-vl
   ```
   Activa `JASPER_MODEL=jasper-qwen3-vl` en `.env` solo cuando supere al modelo base en `pass_rate`, `tool_accuracy` y `0` muletillas.

---

## Pruebas y calidad
```powershell
cd jasper_local
python -m unittest discover -s tests -v
```
El flujo `.github/workflows/ci.yml` ejecuta validación de compilación, tests unitarios/integración de API, compilación de datasets, validación JSON del notebook Colab, `npm run lint` y `npm run build`.
