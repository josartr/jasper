import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Code2,
  FolderCode,
  Menu,
  Plus,
  ShieldCheck,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import { AuditView } from './components/AuditView.tsx';
import { ConsoleView } from './components/ConsoleView.tsx';
import { PythonOllamaView } from './components/PythonOllamaView.tsx';
import { TelemetryView } from './components/TelemetryView.tsx';
import { WorkspaceView } from './components/WorkspaceView.tsx';
import {
  DEFAULT_OLLAMA_MODEL,
  DEFAULT_OLLAMA_URL,
  type OllamaModelTag,
  probeLocalOllama,
  runLocalOllamaAgentTurn,
  speakWithBrowserTts,
  stopBrowserTts,
} from './lib/ollamaClient.ts';
import type {
  AttachedImage,
  AuditLogEntry,
  ChatMessage,
  JasperSession,
  TelemetrySnapshot,
} from './types/jasper.ts';

type ActiveTab = 'console' | 'python' | 'telemetry' | 'workspace' | 'audit';

const STORAGE_KEY = 'jasper_local_sessions_v1';
const OLLAMA_SETTINGS_KEY = 'jasper_ollama_local_v2';

function createFreshSession(): JasperSession {
  const now = new Date().toISOString();
  return {
    id: crypto.randomUUID(),
    title: 'Nueva sesión local',
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

function loadStoredSessions(): JasperSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [createFreshSession()];
    const parsed = JSON.parse(raw) as JasperSession[];
    if (Array.isArray(parsed) && parsed.length > 0) {
      return parsed;
    }
  } catch {
    // Ignore storage corruption
  }
  return [createFreshSession()];
}

function loadOllamaSettings(): { ollamaUrl: string; ollamaModel: string } {
  try {
    const raw = localStorage.getItem(OLLAMA_SETTINGS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        ollamaUrl: typeof parsed.ollamaUrl === 'string' ? parsed.ollamaUrl : DEFAULT_OLLAMA_URL,
        ollamaModel:
          typeof parsed.ollamaModel === 'string' ? parsed.ollamaModel : DEFAULT_OLLAMA_MODEL,
      };
    }
  } catch {
    // Ignore storage error
  }
  return {
    ollamaUrl: DEFAULT_OLLAMA_URL,
    ollamaModel: DEFAULT_OLLAMA_MODEL,
  };
}

const VIEW_TITLES: Record<ActiveTab, string> = {
  console: 'Consola local (Ollama)',
  python: 'Proyecto Python · QLoRA',
  telemetry: 'Telemetría local',
  workspace: 'Espacio de trabajo',
  audit: 'Registro de acciones',
};

export default function App() {
  const [initialSessions] = useState<JasperSession[]>(() => loadStoredSessions());
  const [sessions, setSessions] = useState<JasperSession[]>(initialSessions);
  const [activeSessionId, setActiveSessionId] = useState<string>(initialSessions[0].id);
  const [activeTab, setActiveTab] = useState<ActiveTab>('python');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [initialOllama] = useState(() => loadOllamaSettings());
  const [ollamaUrl, setOllamaUrl] = useState<string>(initialOllama.ollamaUrl);
  const [ollamaModel, setOllamaModel] = useState<string>(initialOllama.ollamaModel);
  const [ollamaStatus, setOllamaStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [detectedModels, setDetectedModels] = useState<OllamaModelTag[]>([]);

  const [sending, setSending] = useState(false);
  const [confirmingToken, setConfirmingToken] = useState<string | null>(null);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [playingMessageId, setPlayingMessageId] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [telemetryLoading, setTelemetryLoading] = useState(false);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [auditEntries, setAuditEntries] = useState<AuditLogEntry[]>([]);
  const [auditLoading, setAuditLoading] = useState(false);

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) || sessions[0];

  useEffect(() => {
    try {
      const compact = sessions.slice(0, 15).map((s) => ({
        ...s,
        messages: s.messages.slice(-40),
      }));
      localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
    } catch {
      // Ignore quota exceeded
    }
  }, [sessions]);

  useEffect(() => {
    try {
      localStorage.setItem(
        OLLAMA_SETTINGS_KEY,
        JSON.stringify({ ollamaUrl, ollamaModel })
      );
    } catch {
      // Ignore storage error
    }
  }, [ollamaUrl, ollamaModel]);

  const checkOllamaConnection = useCallback(async () => {
    setOllamaStatus('checking');
    try {
      const models = await probeLocalOllama(ollamaUrl);
      setDetectedModels(models);
      setOllamaStatus('online');
      const hasCurrent = models.some((m) => m.name === ollamaModel);
      if (!hasCurrent && models.length > 0) {
        const preferred =
          models.find((m) => m.name.includes('qwen3-vl:8b')) ||
          models.find((m) => m.name.includes('qwen3-vl')) ||
          models[0];
        if (preferred) setOllamaModel(preferred.name);
      }
    } catch {
      setOllamaStatus('offline');
    }
  }, [ollamaUrl, ollamaModel]);

  const fetchTelemetry = useCallback(async () => {
    setTelemetryLoading(true);
    try {
      const res = await fetch('/api/telemetry');
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Error de telemetría');
      setTelemetry(data);
      setTelemetryError(null);
    } catch (err) {
      setTelemetryError((err as Error).message);
    } finally {
      setTelemetryLoading(false);
    }
  }, []);

  const fetchAudit = useCallback(async () => {
    setAuditLoading(true);
    try {
      const res = await fetch('/api/audit');
      const data = await res.json();
      if (res.ok && Array.isArray(data.entries)) {
        setAuditEntries(data.entries);
      }
    } catch {
      // Ignore transient poll errors
    } finally {
      setAuditLoading(false);
    }
  }, []);

  useEffect(() => {
    checkOllamaConnection();
    fetchTelemetry();
    fetchAudit();
    const interval = setInterval(fetchTelemetry, 6000);
    return () => {
      clearInterval(interval);
      stopBrowserTts();
    };
  }, [checkOllamaConnection, fetchTelemetry, fetchAudit]);

  const stopAudio = useCallback(() => {
    stopBrowserTts();
    setPlayingMessageId(null);
  }, []);

  const speakMessage = useCallback((messageId: string, text: string) => {
    speakWithBrowserTts(text, {
      onStart: () => setPlayingMessageId(messageId),
      onEnd: () => setPlayingMessageId(null),
    });
  }, []);

  const updateSessionById = useCallback(
    (sessionId: string, updater: (session: JasperSession) => JasperSession) => {
      setSessions((prev) =>
        prev.map((s) => (s.id === sessionId ? updater(s) : s))
      );
    },
    []
  );

  const handleNewSession = () => {
    stopAudio();
    const fresh = createFreshSession();
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setActiveTab('console');
    setMobileMenuOpen(false);
  };

  const handleDeleteSession = (id: string) => {
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createFreshSession();
        setActiveSessionId(fresh.id);
        return [fresh];
      }
      if (id === activeSessionId) {
        setActiveSessionId(remaining[0].id);
      }
      return remaining;
    });
  };

  const handleSendMessage = async (payload: {
    prompt: string;
    image?: AttachedImage;
    voiceMode?: boolean;
  }) => {
    const targetSessionId = activeSession.id;
    const now = new Date().toISOString();

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: payload.prompt,
      timestamp: now,
      voiceInput: payload.voiceMode,
      image: payload.image
        ? {
            dataUrl: payload.image.dataUrl,
            name: payload.image.name,
            mimeType: payload.image.mimeType,
          }
        : undefined,
    };

    const priorMessages = activeSession.messages;

    updateSessionById(targetSessionId, (s) => ({
      ...s,
      title:
        s.messages.length === 0
          ? payload.prompt.slice(0, 42) + (payload.prompt.length > 42 ? '…' : '')
          : s.title,
      updatedAt: now,
      messages: [...s.messages, userMsg],
    }));

    setSending(true);
    try {
      const localRes = await runLocalOllamaAgentTurn({
        sessionId: targetSessionId,
        baseUrl: ollamaUrl,
        model: ollamaModel,
        prompt: payload.prompt,
        voiceMode: Boolean(payload.voiceMode),
        image: payload.image,
        history: priorMessages,
      });

      setOllamaStatus('online');

      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: localRes.reply,
        timestamp: new Date().toISOString(),
        toolTraces: localRes.toolTraces,
        pendingConfirmation: localRes.pendingConfirmation,
      };

      updateSessionById(targetSessionId, (s) => ({
        ...s,
        updatedAt: assistantMsg.timestamp,
        messages: [...s.messages, assistantMsg],
      }));

      fetchTelemetry();
      fetchAudit();

      if (autoSpeak || payload.voiceMode) {
        speakMessage(assistantMsg.id, assistantMsg.content);
      }
    } catch (err) {
      setOllamaStatus('offline');
      const errMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: (err as Error).message,
        timestamp: new Date().toISOString(),
        error: true,
      };
      updateSessionById(targetSessionId, (s) => ({
        ...s,
        updatedAt: errMsg.timestamp,
        messages: [...s.messages, errMsg],
      }));
    } finally {
      setSending(false);
    }
  };

  const handleConfirmAction = async (token: string, approved: boolean) => {
    const targetSessionId = activeSession.id;
    setConfirmingToken(token);
    try {
      const res = await fetch('/api/confirm-action', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          token,
          sessionId: targetSessionId,
          approved,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'No se pudo procesar la confirmación.');
      }

      const followUp: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: data.reply,
        timestamp: new Date().toISOString(),
        toolTraces: data.toolTrace ? [data.toolTrace] : undefined,
      };

      updateSessionById(targetSessionId, (s) => ({
        ...s,
        updatedAt: followUp.timestamp,
        messages: [
          ...s.messages.map((m) =>
            m.pendingConfirmation?.token === token
              ? {
                  ...m,
                  pendingConfirmation: {
                    ...m.pendingConfirmation,
                    status: data.status as 'confirmed' | 'cancelled',
                  },
                }
              : m
          ),
          followUp,
        ],
      }));

      fetchAudit();
      fetchTelemetry();
    } catch (err) {
      const errMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: (err as Error).message,
        timestamp: new Date().toISOString(),
        error: true,
      };
      updateSessionById(targetSessionId, (s) => ({
        ...s,
        messages: [...s.messages, errMsg],
      }));
    } finally {
      setConfirmingToken(null);
    }
  };

  const handleRequestTelemetryAnalysis = () => {
    setActiveTab('console');
    handleSendMessage({
      prompt:
        'Ejecuta un diagnóstico completo de la telemetría local (CPU, RAM, disco y procesos) e indica si existen cuellos de botella.',
    });
  };

  const handleAnalyzeWorkspaceFile = (filePath: string) => {
    setActiveTab('console');
    handleSendMessage({
      prompt: `Lee y analiza el archivo "${filePath}" en busca de errores de sintaxis, problemas lógicos o mejoras técnicas concretas.`,
    });
  };

  const navItems: Array<{ id: ActiveTab; label: string; icon: typeof Terminal }> = [
    { id: 'console', label: 'Consola', icon: Terminal },
    { id: 'python', label: 'Python · Ollama', icon: Code2 },
    { id: 'telemetry', label: 'Telemetría', icon: Activity },
    { id: 'workspace', label: 'Espacio de trabajo', icon: FolderCode },
    { id: 'audit', label: 'Registro de acciones', icon: ShieldCheck },
  ];

  const sidebarContent = (
    <div className="flex flex-col h-full bg-[#0E131B] border-r border-[#1E293B]">
      <div className="h-14 px-5 border-b border-[#1E293B] flex items-center justify-between shrink-0">
        <span className="font-display text-base font-bold tracking-wider text-[#F8FAFC] whitespace-nowrap shrink-0">
          J.A.S.P.E.R.
        </span>
        <button
          type="button"
          onClick={() => setMobileMenuOpen(false)}
          className="lg:hidden p-1.5 text-[#94A3B8] hover:text-white cursor-pointer"
          aria-label="Cerrar menú"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <nav className="p-3 space-y-1 border-b border-[#1E293B]">
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setActiveTab(item.id);
                setMobileMenuOpen(false);
                if (item.id === 'audit') fetchAudit();
                if (item.id === 'telemetry') fetchTelemetry();
              }}
              className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'bg-[#172334] text-[#F8FAFC]'
                  : 'text-[#94A3B8] hover:text-[#E2E8F0] hover:bg-[#141B26]'
              }`}
            >
              <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-[#38BDF8]' : ''}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="flex-1 overflow-y-auto p-3 space-y-1.5 min-h-0">
        <div className="px-2 pb-1 flex items-center justify-between">
          <span className="text-[11px] font-medium text-[#64748B]">Sesiones locales</span>
          <span className="text-[11px] font-mono tabular-nums text-[#475569]">
            {sessions.length}
          </span>
        </div>

        {sessions.map((session) => {
          const active = session.id === activeSession.id && activeTab === 'console';
          return (
            <div
              key={session.id}
              className={`group flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-xs transition-colors ${
                active
                  ? 'bg-[#141E2C] text-[#F8FAFC]'
                  : 'text-[#94A3B8] hover:bg-[#131A24] hover:text-[#E2E8F0]'
              }`}
            >
              <button
                type="button"
                onClick={() => {
                  setActiveSessionId(session.id);
                  setActiveTab('console');
                  setMobileMenuOpen(false);
                }}
                className="flex-1 text-left truncate cursor-pointer"
              >
                {session.title}
              </button>
              <button
                type="button"
                onClick={() => handleDeleteSession(session.id)}
                className="opacity-0 group-hover:opacity-100 focus:opacity-100 p-1 text-[#64748B] hover:text-[#EF4444] transition-opacity cursor-pointer"
                aria-label="Eliminar sesión"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          );
        })}
      </div>

      {/* Real live local engine + host telemetry summary */}
      <div className="p-4 border-t border-[#1E293B] bg-[#0B0F14] space-y-2 shrink-0">
        <div className="flex items-center justify-between text-[11px] text-[#8B98A5]">
          <span>Ollama local</span>
          <span
            className={`font-mono truncate max-w-[130px] ${
              ollamaStatus === 'online'
                ? 'text-[#16A34A]'
                : ollamaStatus === 'checking'
                  ? 'text-[#94A3B8]'
                  : 'text-[#F59E0B]'
            }`}
          >
            {ollamaStatus === 'online'
              ? ollamaModel
              : ollamaStatus === 'checking'
                ? 'verificando'
                : 'desconectado'}
          </span>
        </div>
        <div className="flex items-center justify-between text-[11px] text-[#8B98A5]">
          <span>Nodo local</span>
          <span className="font-mono text-[#64748B] truncate max-w-[120px]">
            {telemetry?.hostname || 'cargando'}
          </span>
        </div>
        {telemetry ? (
          <div className="grid grid-cols-2 gap-2 font-mono tabular-nums text-xs">
            <div className="rounded border border-[#1E293B] bg-[#111720] px-2.5 py-1.5">
              <div className="text-[10px] font-sans text-[#64748B]">CPU</div>
              <div className="text-[#E2E8F0] font-medium">
                {telemetry.cpu.usagePercent.toFixed(1)}%
              </div>
            </div>
            <div className="rounded border border-[#1E293B] bg-[#111720] px-2.5 py-1.5">
              <div className="text-[10px] font-sans text-[#64748B]">RAM</div>
              <div className="text-[#E2E8F0] font-medium">
                {telemetry.memory.usagePercent.toFixed(0)}%
              </div>
            </div>
          </div>
        ) : (
          <div className="h-11 rounded border border-[#1E293B] bg-[#111720] animate-pulse" />
        )}
      </div>
    </div>
  );

  return (
    <div className="h-screen w-screen overflow-hidden flex bg-[#0B0F14] text-[#E6EDF3]">
      <aside className="hidden lg:block w-64 shrink-0 h-full">{sidebarContent}</aside>

      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="w-64 max-w-[80vw] h-full">{sidebarContent}</div>
          <button
            type="button"
            aria-label="Cerrar fondo"
            onClick={() => setMobileMenuOpen(false)}
            className="flex-1 bg-black/60 cursor-pointer"
          />
        </div>
      )}

      <div className="flex-1 flex flex-col min-w-0 h-full">
        <header className="h-14 px-5 border-b border-[#1E293B] bg-[#0D1219] flex items-center justify-between gap-8 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 rounded text-[#94A3B8] hover:text-white hover:bg-[#1A2332] cursor-pointer"
              aria-label="Abrir navegación"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="font-display font-semibold text-[#94A3B8] whitespace-nowrap shrink-0">
                Arturo
              </span>
              <span aria-hidden="true" className="text-[#475569]">/</span>
              <span className="font-display font-semibold text-[#F8FAFC] truncate">
                {VIEW_TITLES[activeTab]}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={handleNewSession}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#172334] hover:bg-[#1F2F45] border border-[#283B54] text-xs font-medium text-[#F1F5F9] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5 text-[#38BDF8]" />
            <span>Nueva sesión</span>
          </button>
        </header>

        <main className="flex-1 min-h-0 overflow-hidden">
          {activeTab === 'console' && (
            <ConsoleView
              messages={activeSession.messages}
              sending={sending}
              confirmingToken={confirmingToken}
              autoSpeak={autoSpeak}
              ollamaModel={ollamaModel}
              ollamaUrl={ollamaUrl}
              ollamaStatus={ollamaStatus}
              onRetryOllama={checkOllamaConnection}
              onOpenPythonSetup={() => setActiveTab('python')}
              onToggleAutoSpeak={() => setAutoSpeak((v) => !v)}
              onSendMessage={handleSendMessage}
              onConfirmAction={handleConfirmAction}
              playingMessageId={playingMessageId}
              onSpeakMessage={speakMessage}
              onStopAudio={stopAudio}
            />
          )}

          {activeTab === 'python' && (
            <PythonOllamaView
              ollamaUrl={ollamaUrl}
              ollamaModel={ollamaModel}
              ollamaStatus={ollamaStatus}
              detectedModels={detectedModels}
              onChangeOllamaUrl={setOllamaUrl}
              onChangeOllamaModel={setOllamaModel}
              onOllamaProbed={(models) => {
                setDetectedModels(models);
                setOllamaStatus('online');
              }}
              onOllamaOffline={() => setOllamaStatus('offline')}
              onGoToConsole={() => setActiveTab('console')}
            />
          )}

          {activeTab === 'telemetry' && (
            <TelemetryView
              telemetry={telemetry}
              loading={telemetryLoading}
              error={telemetryError}
              onRefresh={fetchTelemetry}
              onRequestAnalysis={handleRequestTelemetryAnalysis}
            />
          )}

          {activeTab === 'workspace' && (
            <WorkspaceView onAnalyzeFile={handleAnalyzeWorkspaceFile} />
          )}

          {activeTab === 'audit' && (
            <AuditView
              entries={auditEntries}
              loading={auditLoading}
              onRefresh={fetchAudit}
            />
          )}
        </main>
      </div>
    </div>
  );
}
