# J.A.S.P.E.R. — Agente Autónomo Multimodal Local (Costo Cero)

**J.A.S.P.E.R.** (*Joint Analytical System for Perception, Execution & Reasoning*) es un agente autónomo multimodal **100% local y de costo cero**, optimizado para **Windows 10/11 con 24 GB de RAM**, usando **`qwen3-vl:8b`** en **Ollama** como núcleo único de razonamiento, visión y *tool calling*, sin APIs de pago ni servicios en la nube.

El repositorio incluye dos interfaces complementarias listas para usar:
1. **Agente Python autónomo (`jasper_local/`)**: CLI/voz offline para Windows con memoria SQLite, captura visual (`mss` + Pillow), voz local (`faster-whisper` + `piper-tts`/`pyttsx3`), herramientas de Windows y pipeline completo de fine-tuning **QLoRA**.
2. **Consola Web local (`src/` + `server.ts`)**: Interfaz de ingeniería conectada directamente a tu Ollama local (`http://localhost:11434`), con telemetría real del nodo, explorador de espacio de trabajo, auditoría de herramientas y descarga del paquete `jasper_local.zip`.

---

## Requisitos previos

- **Sistema operativo:** Windows 10/11 (compatible también con Linux/macOS) con **24 GB de RAM** recomendados.
- **Ollama:** [https://ollama.com/download](https://ollama.com/download)
- **Python 3.11 o 3.12** (para el agente autónomo en `jasper_local/`).
- **Node.js 20+** (solo si deseas ejecutar la consola web local).

---

## 1. Descargar la IA local en Ollama (paso obligatorio)

Abre PowerShell y descarga el modelo multimodal base:

```powershell
ollama pull qwen3-vl:8b
```

Verifica que el modelo aparezca disponible:

```powershell
ollama list
```

> **Equipo con menos RAM/VRAM:** puedes sustituir `qwen3-vl:8b` por `qwen3-vl:4b` en `.env`.

---

## 2. Arrancar el Agente Autónomo en Python (`jasper_local/`)

### Instalación (una sola vez en PowerShell)

```powershell
git clone https://github.com/josartr/jasper.git
cd jasper\jasper_local

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Ejecución

- **Modo texto (por defecto):**
  ```powershell
  python main.py
  ```
- **Modo voz bidireccional offline (`faster-whisper` + `piper`/`pyttsx3`):**
  ```powershell
  python main.py --modo voz
  ```
- **Con un modelo ajustado o sesión específica:**
  ```powershell
  python main.py --modelo jasper-qwen3-vl --sesion ingenieria
  ```

### Comandos rápidos dentro del agente
- `/voz` — Cambia a modo voz en caliente.
- `/texto` — Vuelve a modo texto.
- `/estado` — Solicita telemetría inmediata de CPU, RAM, disco y procesos.
- `/limpiar` — Reinicia el historial de la sesión activa en SQLite.
- `salir` — Suspende J.A.S.P.E.R. y cierra la base de datos de forma segura.

### Piper TTS en Windows (opcional)
Si deseas una voz más natural que `pyttsx3`, descarga `piper_windows_amd64.zip` desde `rhasspy/piper` junto con una voz en español (ej. `es_ES-davefx-medium.onnx` + `.onnx.json`) y define `PIPER_BIN` y `PIPER_VOICE_MODEL` en `jasper_local\.env`. Si se dejan vacíos, el sistema activa `pyttsx3` automáticamente.

---

## 3. Arrancar la Consola Web local (opcional)

1. Inicia Ollama permitiendo acceso desde el navegador local (`localhost`):
   - **Windows (PowerShell):**
     ```powershell
     $env:OLLAMA_ORIGINS="*"; ollama serve
     ```
   - **Linux / macOS:**
     ```bash
     OLLAMA_ORIGINS="*" ollama serve
     ```
2. En otra terminal, desde la raíz del repositorio:
   ```powershell
   npm install
   npm run dev
   ```
3. Abre [http://localhost:3000](http://localhost:3000).
   - La pestaña **Consola** se conecta directamente a `http://localhost:11434` con `qwen3-vl:8b` (costo cero), admite pegar capturas (`Ctrl+V`), captura de pantalla y dictado/síntesis nativos del navegador.
   - La pestaña **Python · Ollama** permite inspeccionar cada archivo de `jasper_local/` y descargar `jasper_local.zip`.

---

## 4. Entrenamiento QLoRA e importación a Ollama

Cada turno exitoso en `jasper_local/` se registra automáticamente en `jasper_local/training/raw_logs.jsonl`.

### Paso 1: Compilar el dataset en Windows
```powershell
cd jasper_local
.\.venv\Scripts\Activate.ps1
python training/dataset_builder.py
```
Esto valida, filtra muletillas genéricas, deduplica y combina `training/seed_dataset.jsonl` + `training/raw_logs.jsonl` en `training/dataset_final.jsonl`.

### Paso 2: Entrenar en Google Colab (GPU T4 16 GB gratuita) o GPU NVIDIA local
1. Crea un notebook en Google Colab con acelerador **T4 GPU**.
2. Sube `jasper_local/training/dataset_final.jsonl` y `jasper_local/training/train_qlora.py`.
3. Ejecuta:
   ```bash
   pip install --no-deps unsloth "trl<0.15.0" peft accelerate bitsandbytes datasets
   python train_qlora.py --dataset dataset_final.jsonl --output-dir ./jasper_lora_out --export-gguf
   ```
4. Descarga el archivo cuantizado `*-q4_k_m.gguf` a `jasper_local/training/jasper-qwen3-vl-q4_k_m.gguf`.

### Paso 3: Cargar el modelo ajustado en Ollama
```powershell
cd jasper_local\training
Copy-Item Modelfile.template Modelfile
ollama create jasper-qwen3-vl -f Modelfile
```
Cambia en `jasper_local\.env`:
```ini
JASPER_MODEL=jasper-qwen3-vl
```

---

## Estructura del repositorio

```text
.
├── README.md                  # Esta guía de instalación y arranque
├── server.ts                  # Servidor local Express + Vite para la consola web (sin APIs externas)
├── server/                    # Telemetría local, espacio de trabajo confinado y empaquetador ZIP
├── src/                       # Interfaz web React + Tailwind + cliente directo Ollama local
└── jasper_local/              # Agente autónomo Python para Windows + pipeline QLoRA
    ├── .env.example
    ├── requirements.txt
    ├── README.md
    ├── main.py
    ├── config.py
    ├── core/
    │   ├── brain.py           # Bucle Ollama + tool calling + poda a 2 imágenes + logger QLoRA
    │   └── memory.py          # Memoria persistente en SQLite
    ├── modules/
    │   ├── vision.py          # Captura mss + compresión JPEG 1280px
    │   ├── voice.py           # faster-whisper (small, int8) + piper-tts / pyttsx3
    │   └── tools_windows.py   # Apps Windows, psutil, workspace/, ejecutar_python y pyautogui
    ├── training/
    │   ├── dataset_builder.py
    │   ├── seed_dataset.jsonl # 15 ejemplos iniciales con personalidad J.A.S.P.E.R. y tool_calls
    │   ├── train_qlora.py     # Unsloth 4-bit (r=16, alpha=16) + exportación GGUF q4_k_m
    │   └── Modelfile.template
    └── workspace/             # Directorio aislado de scripts del agente
```

---

## Seguridad operativa integrada

- **100% local y costo cero:** No requiere claves API ni envía capturas, voz o archivos a servidores externos.
- **Sin inyección de shell:** Las aplicaciones autorizadas, scripts Python y binarios externos se ejecutan mediante listas de argumentos (`shell=False`).
- **Confinamiento de archivos:** Todas las lecturas, escrituras y ejecuciones de código están confinadas a `workspace/`.
- **Confirmación explícita ante borrados:** Antes de eliminar archivos, el agente inspecciona si hay scripts `.py` modificados hoy y exige confirmación explícita (`CONFIRMAR`).
- **Protección del sistema operativo:** `cerrar_programa` bloquea procesos críticos de Windows y `pyautogui.FAILSAFE` permite abortar moviendo el cursor a `(0, 0)`.
