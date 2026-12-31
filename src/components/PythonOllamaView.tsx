import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Download,
  FileCode2,
  Loader2,
  PlugZap,
} from 'lucide-react';
import {
  DEFAULT_OLLAMA_URL,
  type OllamaModelTag,
  probeLocalOllama,
} from '../lib/ollamaClient.ts';

interface ProjectFileMeta {
  path: string;
  name: string;
  sizeBytes: number;
  lineCount: number;
}

interface PythonOllamaViewProps {
  ollamaUrl: string;
  ollamaModel: string;
  ollamaStatus: 'checking' | 'online' | 'offline';
  detectedModels: OllamaModelTag[];
  onChangeOllamaUrl: (url: string) => void;
  onChangeOllamaModel: (model: string) => void;
  onOllamaProbed: (models: OllamaModelTag[]) => void;
  onOllamaOffline: () => void;
  onGoToConsole: () => void;
}

const POWERSHELL_SETUP = `ollama pull qwen3-vl:8b
Expand-Archive -Path jasper_local.zip -DestinationPath .
cd jasper_local
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Modo CLI / voz hands-free:
python main.py --modo texto
# Modo Consola Web HUD unificada (FastAPI + WebSocket):
python main.py --modo web`;

const QLORA_STEPS = `# 1. Compilar dataset SFT (train/val estratificado) + DPO:
python training/dataset_builder.py

# 2. En Google Colab (GPU T4 / L4): abre training/jasper_qlora_colab.ipynb
#    o ejecuta:
python training/train_qlora.py --mode sft --dataset dataset_train.jsonl --val-dataset dataset_val.jsonl --export-gguf

# 3. En Windows: importar GGUF q4_k_m + Modelfile generado automáticamente:
cd jasper_local\\training
ollama create jasper-qwen3-vl -f Modelfile

# 4. Evaluar automáticamente base vs ajustado:
cd ..
python training/evaluate_ollama.py --model qwen3-vl:8b --compare-model jasper-qwen3-vl`;

export function PythonOllamaView({
  ollamaUrl,
  ollamaModel,
  ollamaStatus,
  detectedModels,
  onChangeOllamaUrl,
  onChangeOllamaModel,
  onOllamaProbed,
  onOllamaOffline,
  onGoToConsole,
}: PythonOllamaViewProps) {
  const [files, setFiles] = useState<ProjectFileMeta[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('main.py');
  const [fileContent, setFileContent] = useState<string>('');
  const [loadingFile, setLoadingFile] = useState<boolean>(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const [probing, setProbing] = useState(false);
  const [probeError, setProbeError] = useState<string | null>(null);

  const loadFile = useCallback(async (relPath: string) => {
    setSelectedPath(relPath);
    setLoadingFile(true);
    try {
      const res = await fetch(`/api/project/file?path=${encodeURIComponent(relPath)}`);
      const data = await res.json();
      if (res.ok) {
        setFileContent(data.content || '');
      }
    } finally {
      setLoadingFile(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetch('/api/project/files')
      .then((r) => r.json())
      .then((data) => {
        if (!active) return;
        const list = Array.isArray(data.files) ? (data.files as ProjectFileMeta[]) : [];
        setFiles(list);
        const preferred = list.find((f) => f.path === 'main.py') || list[0];
        if (preferred) {
          loadFile(preferred.path);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [loadFile]);

  const handleCopy = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleDownloadCurrentFile = () => {
    const blob = new Blob([fileContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = selectedPath.split('/').pop() || 'archivo.py';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleProbeOllama = async () => {
    setProbing(true);
    setProbeError(null);
    try {
      const models = await probeLocalOllama(ollamaUrl);
      onOllamaProbed(models);
      const preferred =
        models.find((m) => m.name.includes('jasper-qwen3-vl')) ||
        models.find((m) => m.name.includes('qwen3-vl:8b')) ||
        models[0];
      if (preferred) {
        onChangeOllamaModel(preferred.name);
      }
    } catch (err) {
      onOllamaOffline();
      setProbeError((err as Error).message);
    } finally {
      setProbing(false);
    }
  };

  const totalLines = files.reduce((sum, f) => sum + f.lineCount, 0);

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="max-w-6xl mx-auto space-y-8">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#1E293B]">
          <div>
            <h1 className="font-display text-xl font-semibold text-[#F8FAFC]">
              Proyecto modular jasper_local · Windows, Ollama y QLoRA
            </h1>
            <p className="mt-1 text-xs text-[#8B98A5] font-mono tabular-nums">
              {files.length} archivos · {totalLines} líneas · qwen3-vl:8b · SQLite · faster-whisper · Piper/pyttsx3 · Unsloth QLoRA
            </p>
          </div>
          <div className="flex items-center gap-2">
            <a
              href="/api/project/zip"
              download="jasper_local.zip"
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-[#0284C7] hover:bg-[#0369A1] text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Descargar jasper_local.zip</span>
            </a>
          </div>
        </div>

        {/* Modular Project File Explorer & Code Viewer */}
        <section className="rounded-lg border border-[#1E293B] bg-[#0E131B] overflow-hidden grid grid-cols-1 lg:grid-cols-12">
          {/* File tree */}
          <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-[#1E293B] flex flex-col max-h-[540px]">
            <div className="px-4 py-3 border-b border-[#1E293B] bg-[#111720] flex items-center justify-between text-xs">
              <span className="font-display font-semibold text-[#F1F5F9]">jasper_local/</span>
              <span className="font-mono tabular-nums text-[#64748B]">{files.length} archivos</span>
            </div>
            <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
              {files.map((file) => {
                const active = selectedPath === file.path;
                return (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => loadFile(file.path)}
                    className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-left text-xs font-mono transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#172334] text-[#F8FAFC]'
                        : 'text-[#CBD5E1] hover:bg-[#141C27]'
                    }`}
                  >
                    <span className="flex items-center gap-2 min-w-0">
                      <FileCode2 className="w-3.5 h-3.5 text-[#38BDF8] shrink-0" />
                      <span className="truncate">{file.path}</span>
                    </span>
                    <span className="text-[10.5px] tabular-nums text-[#64748B] shrink-0">
                      {file.lineCount}L
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Code Viewer */}
          <div className="lg:col-span-8 flex flex-col bg-[#090D12] max-h-[540px]">
            <div className="px-4 py-2.5 border-b border-[#1E293B] bg-[#111720] flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-xs text-[#F1F5F9] truncate">
                jasper_local/{selectedPath}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleDownloadCurrentFile}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-[#1E293B] bg-[#0B0F14] hover:bg-[#17202D] text-xs text-[#CBD5E1] transition-colors whitespace-nowrap cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Guardar archivo</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleCopy('file', fileContent)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-[#1E293B] bg-[#0B0F14] hover:bg-[#17202D] text-xs text-[#CBD5E1] transition-colors whitespace-nowrap cursor-pointer"
                >
                  {copiedKey === 'file' ? (
                    <Check className="w-3.5 h-3.5 text-[#16A34A]" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                  <span>{copiedKey === 'file' ? 'Copiado' : 'Copiar'}</span>
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-auto">
              {loadingFile ? (
                <div className="p-6 text-xs text-[#8B98A5]">Cargando archivo...</div>
              ) : (
                <pre className="p-4 font-mono text-xs leading-relaxed text-[#E2E8F0]">
                  <code>{fileContent}</code>
                </pre>
              )}
            </div>
          </div>
        </section>

        {/* Windows PowerShell + QLoRA Execution Runbooks */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-lg border border-[#1E293B] bg-[#111720] overflow-hidden flex flex-col">
            <div className="px-4 py-3 border-b border-[#1E293B] flex items-center justify-between">
              <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
                Arranque en Windows (PowerShell)
              </h2>
              <button
                type="button"
                onClick={() => handleCopy('ps', POWERSHELL_SETUP)}
                className="inline-flex items-center gap-1 text-xs text-[#94A3B8] hover:text-white cursor-pointer"
              >
                {copiedKey === 'ps' ? (
                  <Check className="w-3.5 h-3.5 text-[#16A34A]" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedKey === 'ps' ? 'Copiado' : 'Copiar'}</span>
              </button>
            </div>
            <pre className="p-4 bg-[#090D12] font-mono text-xs leading-relaxed text-[#CBD5E1] overflow-x-auto flex-1">
              <code>{POWERSHELL_SETUP}</code>
            </pre>
          </div>

          <div className="rounded-lg border border-[#1E293B] bg-[#111720] overflow-hidden flex flex-col">
            <div className="px-4 py-3 border-b border-[#1E293B] flex items-center justify-between">
              <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
                Entrenamiento QLoRA (Colab T4) e importación a Ollama
              </h2>
              <button
                type="button"
                onClick={() => handleCopy('qlora', QLORA_STEPS)}
                className="inline-flex items-center gap-1 text-xs text-[#94A3B8] hover:text-white cursor-pointer"
              >
                {copiedKey === 'qlora' ? (
                  <Check className="w-3.5 h-3.5 text-[#16A34A]" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedKey === 'qlora' ? 'Copiado' : 'Copiar'}</span>
              </button>
            </div>
            <pre className="p-4 bg-[#090D12] font-mono text-xs leading-relaxed text-[#CBD5E1] overflow-x-auto flex-1">
              <code>{QLORA_STEPS}</code>
            </pre>
          </div>
        </section>

        {/* Local Ollama Connection Card */}
        <section className="rounded-lg border border-[#1E293B] bg-[#111720] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#1A2230]">
            <div>
              <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
                Conexión directa con tu Ollama local ($0)
              </h2>
              <p className="text-xs text-[#8B98A5] mt-0.5">
                Enlaza la pestaña Consola de esta interfaz web a <span className="font-mono">qwen3-vl:8b</span> o a tu modelo ajustado <span className="font-mono">jasper-qwen3-vl</span>.
              </p>
            </div>
            <div className="text-xs font-mono">
              {ollamaStatus === 'online' ? (
                <span className="text-[#16A34A]">Conectado · {ollamaModel}</span>
              ) : ollamaStatus === 'checking' ? (
                <span className="text-[#94A3B8]">Verificando localhost:11434...</span>
              ) : (
                <span className="text-[#F59E0B]">Sin conexión local</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
            <div className="md:col-span-5 space-y-1.5">
              <label className="block text-xs text-[#94A3B8]">Endpoint local</label>
              <input
                type="text"
                value={ollamaUrl}
                onChange={(e) => onChangeOllamaUrl(e.target.value)}
                placeholder={DEFAULT_OLLAMA_URL}
                className="w-full px-3 py-2 rounded-md border border-[#1E293B] bg-[#0B0F14] font-mono text-xs text-[#F1F5F9] focus:outline-none focus:border-[#38BDF8]"
              />
            </div>

            <div className="md:col-span-4 space-y-1.5">
              <label className="block text-xs text-[#94A3B8]">Modelo activo</label>
              {detectedModels.length > 0 ? (
                <select
                  value={ollamaModel}
                  onChange={(e) => onChangeOllamaModel(e.target.value)}
                  className="w-full px-3 py-2 rounded-md border border-[#1E293B] bg-[#0B0F14] font-mono text-xs text-[#F1F5F9] focus:outline-none focus:border-[#38BDF8]"
                >
                  {detectedModels.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name} ({m.sizeGb} GB)
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={ollamaModel}
                  onChange={(e) => onChangeOllamaModel(e.target.value)}
                  placeholder="qwen3-vl:8b"
                  className="w-full px-3 py-2 rounded-md border border-[#1E293B] bg-[#0B0F14] font-mono text-xs text-[#F1F5F9] focus:outline-none focus:border-[#38BDF8]"
                />
              )}
            </div>

            <div className="md:col-span-3">
              <button
                type="button"
                onClick={handleProbeOllama}
                disabled={probing}
                className="w-full inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-md border border-[#334155] bg-[#161E29] hover:bg-[#1E293B] text-xs font-medium text-[#E2E8F0] transition-colors whitespace-nowrap cursor-pointer"
              >
                {probing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-[#38BDF8]" />
                ) : (
                  <PlugZap className="w-3.5 h-3.5 text-[#38BDF8]" />
                )}
                <span>Probar conexión</span>
              </button>
            </div>
          </div>

          {ollamaStatus === 'online' && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs text-[#16A34A]">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>Ollama local operativo ({detectedModels.length} modelo(s) disponibles).</span>
              </div>
              <button
                type="button"
                onClick={onGoToConsole}
                className="text-xs font-medium text-[#38BDF8] hover:underline whitespace-nowrap cursor-pointer"
              >
                Abrir Consola con {ollamaModel}
              </button>
            </div>
          )}

          {probeError && (
            <div className="rounded-md border border-[#3B2A1A] bg-[#14110E] p-3 text-xs flex items-center gap-2 text-[#F59E0B]">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span>{probeError}</span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
