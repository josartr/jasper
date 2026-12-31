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
  DEFAULT_LLM_URL,
  type LLMModelTag,
  probeLocalLLM,
} from '../lib/llmClient.ts';

interface ProjectFileMeta {
  path: string;
  name: string;
  sizeBytes: number;
  lineCount: number;
}

interface LocalEngineViewProps {
  llmUrl: string;
  llmModel: string;
  llmStatus: 'checking' | 'online' | 'offline';
  detectedModels: LLMModelTag[];
  onChangeLlmUrl: (url: string) => void;
  onChangeLlmModel: (model: string) => void;
  onLlmProbed: (models: LLMModelTag[]) => void;
  onLlmOffline: () => void;
  onGoToConsole: () => void;
}

const POWERSHELL_SETUP = `Expand-Archive -Path jasper_local.zip -DestinationPath .
cd jasper_local
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Descarga llama-server oficial (sin compilar C++ ni Ollama):
python setup_runtime.py --backend cpu
# Copia tu modelo .gguf (y mmproj-*.gguf) a jasper_local\\models\\ y verifica:
python setup_runtime.py --check
# Arranca J.A.S.P.E.R. (inicia llama-server automáticamente):
python main.py --modo texto`;

const QLORA_STEPS = `# 1. Compilar dataset SFT v2 (527 ejemplos) + DPO (100 pares):
python training/dataset_builder.py

# 2. En Google Colab (GPU T4 / L4 / A100): abre training/jasper_qlora_colab.ipynb
#    Ajusta MODEL_SIZE="8b" (o "4b") y ejecuta SFT -> DPO (rsLoRA) -> GGUF + mmproj.

# 3. Descarga los .gguf desde Drive a jasper_local\\models\\ y verifica:
python setup_runtime.py --check

# 4. Evalúa el modelo único sobre los 30 casos regresivos (sin Ollama):
python training/evaluate_model.py --model jasper-qwen3-vl`;

export function LocalEngineView({
  llmUrl,
  llmModel,
  llmStatus,
  detectedModels,
  onChangeLlmUrl,
  onChangeLlmModel,
  onLlmProbed,
  onLlmOffline,
  onGoToConsole,
}: LocalEngineViewProps) {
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

  const handleProbeLLM = async () => {
    setProbing(true);
    setProbeError(null);
    try {
      const models = await probeLocalLLM(llmUrl);
      onLlmProbed(models);
      const preferred =
        models.find((m) => m.name.includes('jasper-qwen3-vl')) ||
        models[0];
      if (preferred) {
        onChangeLlmModel(preferred.name);
      }
    } catch (err) {
      onLlmOffline();
      setProbeError((err as Error).message);
    } finally {
      setProbing(false);
    }
  };

  const totalLines = files.reduce((sum, f) => sum + f.lineCount, 0);

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="max-w-6xl mx-auto space-y-8">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#1E293B]">
          <div>
            <h1 className="font-display text-xl font-semibold text-[#F8FAFC]">
              Motor local jasper_local · llama.cpp nativo (sin Ollama)
            </h1>
            <p className="mt-1 text-xs text-[#8B98A5] font-mono tabular-nums">
              {files.length} archivos · {totalLines} líneas · llama-server · SQLite FTS5 · faster-whisper · Piper/pyttsx3 · Unsloth rsLoRA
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

        <section className="rounded-lg border border-[#1E293B] bg-[#0E131B] overflow-hidden grid grid-cols-1 lg:grid-cols-12">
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

        <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="rounded-lg border border-[#1E293B] bg-[#111720] overflow-hidden flex flex-col">
            <div className="px-4 py-3 border-b border-[#1E293B] flex items-center justify-between">
              <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
                Arranque en Windows (PowerShell · llama.cpp)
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
                Entrenamiento QLoRA v2 (Colab) y activación GGUF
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

        <section className="rounded-lg border border-[#1E293B] bg-[#111720] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#1A2230]">
            <div>
              <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
                Estado del servidor local llama-server ($0)
              </h2>
              <p className="text-xs text-[#8B98A5] mt-0.5">
                J.A.S.P.E.R. inicia <span className="font-mono">llama-server</span> automáticamente cargando tu <span className="font-mono">.gguf</span> y <span className="font-mono">mmproj</span> desde <span className="font-mono">jasper_local/models/</span>.
              </p>
            </div>
            <div className="text-xs font-mono">
              {llmStatus === 'online' ? (
                <span className="text-[#16A34A]">Conectado · {llmModel}</span>
              ) : llmStatus === 'checking' ? (
                <span className="text-[#94A3B8]">Verificando {DEFAULT_LLM_URL}...</span>
              ) : (
                <span className="text-[#F59E0B]">Sin conexión local</span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
            <div className="md:col-span-5 space-y-1.5">
              <label className="block text-xs text-[#94A3B8]">Endpoint OpenAI-compatible local</label>
              <input
                type="text"
                value={llmUrl}
                onChange={(e) => onChangeLlmUrl(e.target.value)}
                placeholder={DEFAULT_LLM_URL}
                className="w-full px-3 py-2 rounded-md border border-[#1E293B] bg-[#0B0F14] font-mono text-xs text-[#F1F5F9] focus:outline-none focus:border-[#38BDF8]"
              />
            </div>

            <div className="md:col-span-4 space-y-1.5">
              <label className="block text-xs text-[#94A3B8]">Modelo activo</label>
              {detectedModels.length > 0 ? (
                <select
                  value={llmModel}
                  onChange={(e) => onChangeLlmModel(e.target.value)}
                  className="w-full px-3 py-2 rounded-md border border-[#1E293B] bg-[#0B0F14] font-mono text-xs text-[#F1F5F9] focus:outline-none focus:border-[#38BDF8]"
                >
                  {detectedModels.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name} {m.sizeGb > 0 ? `(${m.sizeGb} GB)` : ''}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={llmModel}
                  onChange={(e) => onChangeLlmModel(e.target.value)}
                  placeholder="jasper-qwen3-vl"
                  className="w-full px-3 py-2 rounded-md border border-[#1E293B] bg-[#0B0F14] font-mono text-xs text-[#F1F5F9] focus:outline-none focus:border-[#38BDF8]"
                />
              )}
            </div>

            <div className="md:col-span-3">
              <button
                type="button"
                onClick={handleProbeLLM}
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

          {llmStatus === 'online' && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs text-[#16A34A]">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>llama-server operativo ({detectedModels.length} modelo(s) disponibles).</span>
              </div>
              <button
                type="button"
                onClick={onGoToConsole}
                className="text-xs font-medium text-[#38BDF8] hover:underline whitespace-nowrap cursor-pointer"
              >
                Abrir Consola con {llmModel}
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
