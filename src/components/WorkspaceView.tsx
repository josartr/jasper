import { useCallback, useEffect, useState } from 'react';
import { FileCode2, Folder, Plus, RefreshCw, Save, Terminal } from 'lucide-react';
import type { WorkspaceFileEntry } from '../types/jasper.ts';

interface WorkspaceViewProps {
  onAnalyzeFile: (filePath: string) => void;
}

export function WorkspaceView({ onAnalyzeFile }: WorkspaceViewProps) {
  const [files, setFiles] = useState<WorkspaceFileEntry[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [content, setContent] = useState('');
  const [originalContent, setOriginalContent] = useState('');
  const [loadingFile, setLoadingFile] = useState(false);
  const [saving, setSaving] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [creatingNew, setCreatingNew] = useState(false);
  const [newFilePath, setNewFilePath] = useState('');

  const loadFiles = useCallback(async () => {
    setLoadingList(true);
    setErrorMessage(null);
    try {
      const res = await fetch('/api/workspace/files');
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Error al listar archivos.');
      setFiles(data.files || []);
    } catch (err) {
      setErrorMessage((err as Error).message);
    } finally {
      setLoadingList(false);
    }
  }, []);

  const openFile = useCallback(async (filePath: string) => {
    setSelectedPath(filePath);
    setLoadingFile(true);
    setStatusMessage(null);
    setErrorMessage(null);
    try {
      const res = await fetch(`/api/workspace/file?path=${encodeURIComponent(filePath)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'No se pudo leer el archivo.');
      setContent(data.content);
      setOriginalContent(data.content);
    } catch (err) {
      setErrorMessage((err as Error).message);
    } finally {
      setLoadingFile(false);
    }
  }, []);

  useEffect(() => {
    loadFiles();
  }, [loadFiles]);

  useEffect(() => {
    if (!selectedPath && files.length > 0) {
      const preferred =
        files.find((f) => f.path === 'src/pipeline.cpp') ||
        files.find((f) => f.type === 'file');
      if (preferred) {
        openFile(preferred.path);
      }
    }
  }, [files, selectedPath, openFile]);

  const handleSave = async () => {
    if (!selectedPath || saving) return;
    setSaving(true);
    setStatusMessage(null);
    setErrorMessage(null);
    try {
      const res = await fetch('/api/workspace/file', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: selectedPath, content }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'No se pudo guardar.');
      setOriginalContent(content);
      setStatusMessage(`Guardado: ${data.path} (${data.lineCount} líneas)`);
      loadFiles();
    } catch (err) {
      setErrorMessage((err as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const handleCreateFile = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newFilePath.trim().replace(/^\/+/, '');
    if (!trimmed) return;
    setSaving(true);
    setErrorMessage(null);
    try {
      const res = await fetch('/api/workspace/file', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: trimmed, content: '' }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Error al crear archivo.');
      setNewFilePath('');
      setCreatingNew(false);
      await loadFiles();
      await openFile(data.path);
      setStatusMessage(`Archivo creado: ${data.path}`);
    } catch (err) {
      setErrorMessage((err as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const isDirty = content !== originalContent;
  const lineCount = content.split('\n').length;

  return (
    <div className="h-full flex flex-col lg:flex-row min-h-0">
      {/* Left file tree */}
      <div className="w-full lg:w-72 border-b lg:border-b-0 lg:border-r border-[#1E293B] bg-[#0E131B] flex flex-col shrink-0 max-h-64 lg:max-h-none">
        <div className="px-4 py-3.5 border-b border-[#1E293B] flex items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
              Espacio de trabajo
            </h2>
            <p className="text-[11px] font-mono text-[#64748B]">jasper_local/workspace/</p>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setCreatingNew((v) => !v)}
              className="p-1.5 rounded text-[#94A3B8] hover:text-white hover:bg-[#1A2332] transition-colors cursor-pointer"
              title="Nuevo archivo"
              aria-label="Nuevo archivo"
            >
              <Plus className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={loadFiles}
              className="p-1.5 rounded text-[#94A3B8] hover:text-white hover:bg-[#1A2332] transition-colors cursor-pointer"
              title="Actualizar listado"
              aria-label="Actualizar listado"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingList ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>

        {creatingNew && (
          <form
            onSubmit={handleCreateFile}
            className="p-3 border-b border-[#1E293B] bg-[#111720] space-y-2"
          >
            <input
              type="text"
              value={newFilePath}
              onChange={(e) => setNewFilePath(e.target.value)}
              placeholder="ruta/archivo.py"
              className="w-full px-2.5 py-1.5 rounded border border-[#334155] bg-[#0B0F14] text-xs font-mono text-[#F1F5F9] placeholder:text-[#64748B] focus:outline-none focus:border-[#38BDF8]"
            />
            <div className="flex items-center gap-2">
              <button
                type="submit"
                disabled={saving || !newFilePath.trim()}
                className="px-3 py-1 rounded bg-[#0284C7] hover:bg-[#0369A1] text-xs font-medium text-white cursor-pointer"
              >
                Crear
              </button>
              <button
                type="button"
                onClick={() => setCreatingNew(false)}
                className="px-3 py-1 rounded text-xs text-[#94A3B8] hover:text-white cursor-pointer"
              >
                Cancelar
              </button>
            </div>
          </form>
        )}

        <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
          {files.map((entry) => {
            if (entry.type === 'directory') {
              return (
                <div
                  key={entry.path}
                  className="flex items-center gap-2 px-2.5 py-1.5 text-xs font-mono text-[#64748B]"
                >
                  <Folder className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate">{entry.path}/</span>
                </div>
              );
            }

            const active = selectedPath === entry.path;
            return (
              <button
                key={entry.path}
                type="button"
                onClick={() => openFile(entry.path)}
                className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-left text-xs font-mono transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#172334] text-[#F8FAFC]'
                    : 'text-[#CBD5E1] hover:bg-[#141C27]'
                }`}
              >
                <span className="flex items-center gap-2 min-w-0">
                  <FileCode2 className="w-3.5 h-3.5 text-[#38BDF8] shrink-0" />
                  <span className="truncate">{entry.path}</span>
                </span>
                <span className="text-[10.5px] tabular-nums text-[#64748B] shrink-0">
                  {entry.sizeBytes < 1024
                    ? `${entry.sizeBytes}B`
                    : `${(entry.sizeBytes / 1024).toFixed(1)}K`}
                </span>
              </button>
            );
          })}

          {!loadingList && files.length === 0 && (
            <p className="px-3 py-4 text-xs text-[#64748B]">
              Sin archivos en el espacio de trabajo.
            </p>
          )}
        </div>
      </div>

      {/* Right editor pane */}
      <div className="flex-1 flex flex-col min-h-0 bg-[#0B0F14]">
        <div className="px-5 py-3 border-b border-[#1E293B] bg-[#111720] flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-xs font-mono text-[#F1F5F9]">
              <span className="truncate">{selectedPath || 'Ningún archivo seleccionado'}</span>
              {isDirty && (
                <>
                  <span aria-hidden="true" className="text-[#475569]">·</span>
                  <span className="font-sans text-[#F59E0B]">Modificado</span>
                </>
              )}
            </div>
            {statusMessage && (
              <p className="text-[11px] text-[#16A34A] mt-0.5">{statusMessage}</p>
            )}
            {errorMessage && (
              <p className="text-[11px] text-[#EF4444] mt-0.5">{errorMessage}</p>
            )}
          </div>

          <div className="flex items-center gap-2">
            {selectedPath && (
              <>
                <button
                  type="button"
                  onClick={() => onAnalyzeFile(selectedPath)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md border border-[#334155] bg-[#161E29] hover:bg-[#1E293B] text-xs font-medium text-[#E2E8F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Terminal className="w-3.5 h-3.5 text-[#38BDF8]" />
                  <span>Analizar con J.A.S.P.E.R.</span>
                </button>
                <button
                  type="button"
                  onClick={handleSave}
                  disabled={!isDirty || saving}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-40 text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Save className="w-3.5 h-3.5" />
                  <span>{saving ? 'Guardando...' : 'Guardar'}</span>
                </button>
              </>
            )}
          </div>
        </div>

        <div className="flex-1 min-h-0 flex overflow-hidden">
          {loadingFile ? (
            <div className="p-6 text-xs text-[#8B98A5]">Cargando contenido del archivo...</div>
          ) : selectedPath ? (
            <div className="flex-1 flex min-h-0 overflow-auto">
              <div
                aria-hidden="true"
                className="select-none py-4 px-3 text-right font-mono text-xs leading-6 text-[#475569] bg-[#0D1219] border-r border-[#1A2230] tabular-nums"
              >
                {Array.from({ length: lineCount }, (_, i) => (
                  <div key={i}>{i + 1}</div>
                ))}
              </div>
              <textarea
                value={content}
                onChange={(e) => setContent(e.target.value)}
                spellCheck={false}
                className="flex-1 p-4 bg-transparent font-mono text-xs leading-6 text-[#E2E8F0] focus:outline-none resize-none min-h-full"
              />
            </div>
          ) : (
            <div className="p-8 text-sm text-[#8B98A5]">
              Selecciona un archivo del panel izquierdo para inspeccionar o editar.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
