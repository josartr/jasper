# J.A.S.P.E.R. Local (Windows 10/11 · 24 GB RAM · Costo Cero)

**J.A.S.P.E.R.** (*Joint Analytical System for Perception, Execution & Reasoning*) es un agente autónomo multimodal 100% local diseñado para Arturo, impulsado por **`qwen3-vl:8b`** en **Ollama** como motor único de razonamiento, visión y *tool calling*, con memoria persistente en SQLite, voz offline y pipeline integrado de fine-tuning **QLoRA**.

---

## 1. Requisitos previos en Windows

1. **Python 3.11 o 3.12** instalado y añadido al `PATH`.
2. **Ollama para Windows** instalado desde https://ollama.com/download.
3. **24 GB de RAM** (y GPU NVIDIA opcional; si corre en CPU+RAM con cuantización Q4_K_M consume ~6.5–8 GB).

---

## 2. Instalación rápida en PowerShell (Windows)

```powershell
# 1. Descargar el modelo multimodal base (costo cero)
ollama pull qwen3-vl:8b

# 2. Entrar a la carpeta del proyecto y crear entorno virtual
cd jasper_local
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias locales
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Copiar configuración base
Copy-Item .env.example .env

# 5. Ejecutar J.A.S.P.E.R. (modo texto por defecto, o --modo voz)
python main.py
# Para iniciar directamente en modo voz:
python main.py --modo voz
```

### Piper TTS en Windows (opcional, mejor calidad vocal que `pyttsx3`)
1. Descarga `piper_windows_amd64.zip` desde los releases de `rhasspy/piper`.
2. Descarga una voz en español (por ejemplo `es_ES-davefx-medium.onnx` y su `.onnx.json`).
3. Define `PIPER_BIN` y `PIPER_VOICE_MODEL` en `.env`. Si no se configuran, `modules/voice.py` hace fallback automático a `pyttsx3`.

---

## 3. Flujo de Fine-Tuning QLoRA (Google Colab T4 gratuita o GPU NVIDIA local)

El registro de conversaciones está desactivado por defecto. Para activarlo, configura `JASPER_ENABLE_TRAINING_LOGS=true` en `.env`. Los turnos se escriben en `training/raw_logs.jsonl` con `approved: false`; revisa y aprueba manualmente solo ejemplos sin información sensible y con respuestas correctas.

### Paso A: Construir el dataset supervisado en Windows
```powershell
.\.venv\Scripts\Activate.ps1
python training/dataset_builder.py
```
Esto valida y combina la semilla con registros que tengan `approved: true`. Antes de aprobar un turno, revisa manualmente el prompt, las respuestas, las salidas de herramientas y cualquier dato sensible; el opt-in solo controla el registro local, no equivale a una aprobación para entrenar. Los turnos que usaron imágenes se excluyen porque no se guardan las imágenes y convertirlos a texto produciría ejemplos engañosos.

Este pipeline ajusta principalmente comportamiento lingüístico y uso de herramientas. No entrena la percepción visual: el ajuste mantiene congeladas las capas de visión y necesita un dataset multimodal real (imágenes vinculadas a instrucciones) para mejorar esa capacidad.

### Paso B: Entrenar con Unsloth en Google Colab (GPU T4 16 GB gratuita)
1. Abre un notebook nuevo en Google Colab con entorno de ejecución **T4 GPU**.
2. Sube `training/dataset_final.jsonl` y `training/train_qlora.py`.
3. Ejecuta en la primera celda:
```bash
pip install --no-deps unsloth "trl<0.15.0" peft accelerate bitsandbytes datasets
python train_qlora.py --dataset dataset_final.jsonl --output-dir ./jasper_lora_out --export-gguf
```
4. Descarga el archivo cuantizado `jasper-qwen3-vl-q4_k_m.gguf` (desde `./jasper_lora_out_gguf/`) a `jasper_local/training/`.

### Paso C: Importar tu modelo ajustado a Ollama en Windows
```powershell
cd jasper_local\training
Copy-Item Modelfile.template Modelfile
# Verifica que FROM apunte a ./jasper-qwen3-vl-q4_k_m.gguf
ollama create jasper-qwen3-vl -f Modelfile

# Prueba directa
ollama run jasper-qwen3-vl "Revisa estado operativo."
```
### Paso D: Comparar el modelo antes de activarlo
Con Ollama activo, ejecuta desde `jasper_local/`:
```powershell
cd ..
python training/evaluate_ollama.py --model qwen3-vl:8b --compare-model jasper-qwen3-vl
```
El informe local `training/evaluation_results.json` conserva las respuestas junto a una rúbrica para revisión humana; no calcula una puntuación semántica automática. Los casos actuales son textuales y no miden visión ni ejecución real de herramientas. Activa el modelo ajustado en `.env` solo después de revisar la comparación:
```ini
JASPER_MODEL=jasper-qwen3-vl
```

---

## 4. Seguridad operativa integrada
- Las rutas de archivos se confinan dentro de `workspace/`; esto no convierte la ejecución de Python en una sandbox del sistema operativo.
- `abrir_programa` usa una lista blanca de ejecutables con `shell=False` (sin inyección de shell).
- `cerrar_programa` bloquea procesos críticos del sistema operativo Windows.
- `gestionar_archivo(accion="eliminar", ...)` siempre exige confirmación explícita (`CONFIRMAR`) en consola.
- La ejecución de Python está desactivada por defecto. Habilitar `JASPER_ALLOW_PYTHON_EXECUTION=true` permite que el script actúe con los permisos de tu usuario; limitar la ruta y el tiempo no constituye una sandbox.
- Ejecuta `python -m unittest discover -s tests` desde `jasper_local/` para validar el filtrado del dataset.
- `pyautogui.FAILSAFE = True` activo: mover el cursor a la esquina superior izquierda aborta cualquier acción GUI.
