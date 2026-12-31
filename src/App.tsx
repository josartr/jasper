import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Bell,
  Brain,
  Code2,
  Database,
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
import { MemoryProactiveView } from './components/MemoryProactiveView.tsx';
import { PythonOllamaView } from './components/PythonOllamaView.tsx';
import { TelemetryView } from './components/TelemetryView.tsx';
import { TrainingView } from './components/TrainingView.tsx';
import { WorkspaceView } from './components/WorkspaceView.tsx';
import {
  ackAlert,
  apiFetch,
  fetchAlerts,
  fetchBackendHealth,
  openJasperWebSocket,
  speakWithBrowserTts,
  stopBrowserTts,
  streamChatTurn,
} from './lib/jasperApi.ts';
import { DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL } from './lib/ollamaClient.ts';
import type {
  AgentStreamEvent,
  AttachedImage,
  AuditLogEntry,
  ChatMessage,
  JasperSession,
  OllamaModelTag,
  PendingConfirmation,
  ProactiveAlert,
  TelemetrySnapshot,
  ToolExecutionTrace,
  TurnMetrics,
} from './types/jasper.ts';

type ActiveTab = 'console' | 'python' | 'telemetry' | 'workspace' | 'memory' | 'training' | 'audit';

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
  return { ollamaUrl: DEFAULT_OLLAMA_URL, ollamaModel: DEFAULT_OLLAMA_MODEL };
}

const VIEW_TITLES: Record<ActiveTab, string> = {
  console: 'Consola local (FastAPI + Ollama)',
  python: 'Proyecto Python · QLoRA',
  telemetry: 'Telemetría local',
  workspace: 'Espacio de trabajo',
  memory: 'Memoria & Vigilancia',
  training: 'Entrenamiento & DPO',
  audit: 'Registro de acciones',
};

export default function App() {
  const [sessions, setSessions] = useState<JasperSession[]>([createFreshSession()]);
  const [activeSessionId, setActiveSessionId] = useState<string>(() => sessions[0]?.id || 'default');
  const [activeTab, setActiveTab] = useState<ActiveTab>('console');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [initialOllama] = useState(() => loadOllamaSettings());
  const [ollamaUrl, setOllamaUrl] = useState<string>(initialOllama.ollamaUrl);
  const [ollamaModel, setOllamaModel] = useState<string>(initialOllama.ollamaModel);
  const [ollamaStatus, setOllamaStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [detectedModels, setDetectedModels] = useState<OllamaModelTag[]>([]);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  const [sending, setSending] = useState(false);
  const [confirmingToken, setConfirmingToken] = useState<string | null>(null);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [playingMessageId, setPlayingMessageId] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [telemetryLoading, setTelemetryLoading] = useState(false);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [auditEntries, setAuditEntries] = useState<AuditLogEntry[]>([]);
  const [auditLoading, setAuditLoading] = useState(false);
  const [activeAlerts, setActiveAlerts] = useState<ProactiveAlert[]>([]);
  const wsRef = useRef<WebSocket | null>(null);

  const activeSession = sessions.find((s) => s.id === activeSessionId) || sessions[0];

  useEffect(() => {
    try {
      localStorage.setItem(OLLAMA_SETTINGS_KEY, JSON.stringify({ ollamaUrl, ollamaModel }));
    } catch {
      // Ignore storage error
    }
  }, [ollamaUrl, ollamaModel]);

  const loadSessionsFromBackend = useCallback(async () => {
    try {
      const data = await apiFetch<{
        sessions: Array<{ id: string; title: string; summary?: string; created_at: string; updated_at: string; message_count?: number }>;
      }>('/api/sessions');
      if (Array.isArray(data.sessions) && data.sessions.length > 0) {
        const mapped: JasperSession[] = data.sessions.map((s) => ({
          id: s.id,
          title: s.title,
          summary: s.summary,
          createdAt: s.created_at,
          updatedAt: s.updated_at,
          messageCount: s.message_count,
          messages: [],
        }));
        setSessions(mapped);
        setActiveSessionId(mapped[0].id);
        return mapped[0].id;
      }
    } catch {
      // Keep local fallback session
    }
    return null;
  }, []);

  const loadSessionMessages = useCallback(async (sessionId: string) => {
    try {
      const data = await apiFetch<{
        messages: Array<{
          id?: number;
          role: string;
          content: string;
          thinking?: string;
          metrics?: TurnMetrics;
          created_at?: string;
        }>;
      }>(`/api/sessions/${encodeURIComponent(sessionId)}`);
      const visible: ChatMessage[] = (data.messages || [])
        .filter((m) => m.role === 'user' || m.role === 'assistant')
        .filter((m) => m.content && m.content.trim().length > 0)
        .map((m) => ({
          id: String(m.id ?? crypto.randomUUID()),
          role: m.role as 'user' | 'assistant',
          content: m.content,
          thinking: m.thinking,
          metrics: m.metrics,
          timestamp: m.created_at || new Date().toISOString(),
        }));
      setSessions((prev) =>
        prev.map((s) => (s.id === sessionId ? { ...s, messages: visible } : s))
      );
    } catch {
      // Ignore if session not yet created on backend
    }
  }, []);

  const checkOllamaConnection = useCallback(async () => {
    setOllamaStatus('checking');
    try {
      const health = await fetchBackendHealth();
      setBackendOnline(true);
      setDetectedModels(health.models || []);
      setOllamaStatus(health.ollamaOnline ? 'online' : 'offline');
      if (health.ollamaHost) setOllamaUrl(health.ollamaHost);
      if (health.model) setOllamaModel(health.model);
    } catch {
      setBackendOnline(false);
      setOllamaStatus('offline');
    }
  }, []);

  const fetchTelemetry = useCallback(async () => {
    setTelemetryLoading(true);
    try {
      const data = await apiFetch<TelemetrySnapshot>('/api/telemetry');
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
      const data = await apiFetch<{ entries: AuditLogEntry[] }>('/api/audit');
      if (Array.isArray(data.entries)) setAuditEntries(data.entries);
    } catch {
      // Ignore transient poll errors
    } finally {
      setAuditLoading(false);
    }
  }, []);

  const loadAlerts = useCallback(async () => {
    try {
      const data = await fetchAlerts(true);
      setActiveAlerts(data.alerts || []);
    } catch {
      // Ignore
    }
  }, []);

  useEffect(() => {
    checkOllamaConnection();
    fetchTelemetry();
    fetchAudit();
    loadAlerts();
    loadSessionsFromBackend().then((sid) => {
      if (sid) loadSessionMessages(sid);
    });
    const interval = setInterval(() => {
      fetchTelemetry();
      loadAlerts();
    }, 6000);
    return () => {
      clearInterval(interval);
      stopBrowserTts();
    };
  }, [checkOllamaConnection, fetchTelemetry, fetchAudit, loadAlerts, loadSessionsFromBackend, loadSessionMessages]);

  // Subscribe to proactive alerts via WebSocket
  useEffect(() => {
    if (!backendOnline) return;
    wsRef.current?.close();
    const ws = openJasperWebSocket(activeSessionId, (ev: AgentStreamEvent) => {
      if (ev.type === 'proactive_alert' || ev.type === 'reminder_due') {
        loadAlerts();
      }
    });
    wsRef.current = ws;
    return () => {
      ws?.close();
    };
  }, [activeSessionId, backendOnline, loadAlerts]);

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
      setSessions((prev) => prev.map((s) => (s.id === sessionId ? updater(s) : s)));
    },
    []
  );

  const handleNewSession = async () => {
    stopAudio();
    try {
      const created = await apiFetch<{ id: string; title: string; created_at: string; updated_at: string }>(
        '/api/sessions',
        { method: 'POST', body: JSON.stringify({ title: 'Nueva sesión local' }) }
      );
      const fresh: JasperSession = {
        id: created.id,
        title: created.title,
        createdAt: created.created_at,
        updatedAt: created.updated_at,
        messages: [],
      };
      setSessions((prev) => [fresh, ...prev]);
      setActiveSessionId(fresh.id);
    } catch {
      const fresh = createFreshSession();
      setSessions((prev) => [fresh, ...prev]);
      setActiveSessionId(fresh.id);
    }
    setActiveTab('console');
    setMobileMenuOpen(false);
  };

  const handleDeleteSession = async (id: string) => {
    try {
      await apiFetch(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
    } catch {
      // Ignore network error
    }
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createFreshSession();
        setActiveSessionId(fresh.id);
        return [fresh];
      }
      if (id === activeSessionId) setActiveSessionId(remaining[0].id);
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

    const assistantMsgId = crypto.randomUUID();
    const assistantPlaceholder: ChatMessage = {
      id: assistantMsgId,
      role: 'assistant',
      content: '',
      timestamp: now,
      toolTraces: [],
    };

    updateSessionById(targetSessionId, (s) => ({
      ...s,
      title:
        s.messages.length === 0
          ? payload.prompt.slice(0, 42) + (payload.prompt.length > 42 ? '…' : '')
          : s.title,
      updatedAt: now,
      messages: [...s.messages, userMsg, assistantPlaceholder],
    }));

    setSending(true);
    let finalText = '';
    try {
      await streamChatTurn({
        sessionId: targetSessionId,
        prompt: payload.prompt,
        voiceMode: Boolean(payload.voiceMode),
        image: payload.image,
        model: ollamaModel,
        onEvent: (ev) => {
          if (ev.type === 'token') {
            const delta = String(ev.payload.delta || '');
            finalText += delta;
            updateSessionById(targetSessionId, (s) => ({
              ...s,
              messages: s.messages.map((m) =>
                m.id === assistantMsgId ? { ...m, content: m.content + delta } : m
              ),
            }));
          } else if (ev.type === 'tool_result') {
            const trace = ev.payload as unknown as ToolExecutionTrace;
            updateSessionById(targetSessionId, (s) => ({
              ...s,
              messages: s.messages.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, toolTraces: [...(m.toolTraces || []), trace] }
                  : m
              ),
            }));
          } else if (ev.type === 'confirmation_required') {
            const pending = ev.payload as unknown as PendingConfirmation;
            updateSessionById(targetSessionId, (s) => ({
              ...s,
              messages: s.messages.map((m) =>
                m.id === assistantMsgId ? { ...m, pendingConfirmation: pending } : m
              ),
            }));
          } else if (ev.type === 'done') {
            finalText = String(ev.payload.reply || finalText);
            setOllamaStatus('online');
            updateSessionById(targetSessionId, (s) => ({
              ...s,
              updatedAt: new Date().toISOString(),
              messages: s.messages.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      content: finalText,
                      thinking: String(ev.payload.thinking || ''),
                      metrics: ev.payload.metrics as TurnMetrics,
                    }
                  : m
              ),
            }));
          } else if (ev.type === 'error') {
            const errMsg = String(ev.payload.message || 'Error en inferencia local.');
            setOllamaStatus('offline');
            updateSessionById(targetSessionId, (s) => ({
              ...s,
              messages: s.messages.map((m) =>
                m.id === assistantMsgId ? { ...m, content: errMsg, error: true } : m
              ),
            }));
          }
        },
      });

      fetchTelemetry();
      fetchAudit();

      if ((autoSpeak || payload.voiceMode) && finalText) {
        speakMessage(assistantMsgId, finalText);
      }
    } catch (err) {
      setOllamaStatus('offline');
      updateSessionById(targetSessionId, (s) => ({
        ...s,
        messages: s.messages.map((m) =>
          m.id === assistantMsgId
            ? { ...m, content: (err as Error).message, error: true }
            : m
        ),
      }));
    } finally {
      setSending(false);
    }
  };

  const handleConfirmAction = async (token: string, approved: boolean) => {
    const targetSessionId = activeSession.id;
    setConfirmingToken(token);
    try {
      const data = await apiFetch<{
        status: 'confirmed' | 'cancelled';
        reply: string;
        toolTrace?: ToolExecutionTrace;
      }>('/api/confirm-action', {
        method: 'POST',
        body: JSON.stringify({ token, sessionId: targetSessionId, approved }),
      });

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
                  pendingConfirmation: { ...m.pendingConfirmation, status: data.status },
                }
              : m
          ),
          followUp,
        ],
      }));
      fetchAudit();
      fetchTelemetry();
    } catch (err) {
      updateSessionById(targetSessionId, (s) => ({
        ...s,
        messages: [
          ...s.messages,
          {
            id: crypto.randomUUID(),
            role: 'assistant',
            content: (err as Error).message,
            timestamp: new Date().toISOString(),
            error: true,
          },
        ],
      }));
    } finally {
      setConfirmingToken(null);
    }
  };

  const navItems: Array<{ id: ActiveTab; label: string; icon: typeof Terminal; badge?: number }> = [
    { id: 'console', label: 'Consola', icon: Terminal },
    { id: 'memory', label: 'Memoria & Alertas', icon: Brain, badge: activeAlerts.length || undefined },
    { id: 'training', label: 'Entrenamiento QLoRA', icon: Database },
    { id: 'python', label: 'Python · Ollama', icon: Code2 },
    { id: 'telemetry', label: 'Telemetría', icon: Activity },
    { id: 'workspace', label: 'Espacio de trabajo', icon: FolderCode },
    { id: 'audit', label: 'Registro de acciones', icon: ShieldCheck },
  ];

  const sidebarContent = (
    <div className="flex flex-col h-full bg-[#0E131B] border-r border-[#1E293B]">
      <div className="h-14 px-5 border-b border-[#1E293B] flex items-center justify-between shrink-0">
        <span className="font-display text-base font-bold tracking-wider text-[#F8FAFC] whitespace-nowrap shrink-0">
          J.A.S.P.E.R. <span className="text-[10px] font-mono text-[#38BDF8]">v2</span>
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
                if (item.id === 'memory') loadAlerts();
              }}
              className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'bg-[#172334] text-[#F8FAFC]'
                  : 'text-[#94A3B8] hover:text-[#E2E8F0] hover:bg-[#141B26]'
              }`}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-[#38BDF8]' : ''}`} />
                <span className="truncate">{item.label}</span>
              </span>
              {item.badge ? (
                <span className="px-1.5 py-0.5 rounded-full bg-[#F59E0B]/20 text-[#FCD34D] text-[10px] font-mono">
                  {item.badge}
                </span>
              ) : null}
            </button>
          );
        })}
      </nav>

      <div className="flex-1 overflow-y-auto p-3 space-y-1.5 min-h-0">
        <div className="px-2 pb-1 flex items-center justify-between">
          <span className="text-[11px] font-medium text-[#64748B]">Sesiones SQLite</span>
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
                  loadSessionMessages(session.id);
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

      <div className="p-4 border-t border-[#1E293B] bg-[#0B0F14] space-y-2 shrink-0">
        <div className="flex items-center justify-between text-[11px] text-[#8B98A5]">
          <span>Motor Python</span>
          <span className={`font-mono ${backendOnline ? 'text-[#16A34A]' : 'text-[#EF4444]'}`}>
            {backendOnline ? 'activo' : 'offline'}
          </span>
        </div>
        <div className="flex items-center justify-between text-[11px] text-[#8B98A5]">
          <span>Ollama</span>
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

        {activeAlerts.length > 0 && activeTab !== 'memory' && (
          <div className="px-5 py-2 border-b border-[#78350F] bg-[#1B140C] flex items-center justify-between gap-3 text-xs text-[#FCD34D]">
            <div className="flex items-center gap-2 min-w-0">
              <Bell className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">{activeAlerts[0].message}</span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setActiveTab('memory')}
                className="underline hover:text-white cursor-pointer"
              >
                Ver
              </button>
              <button
                type="button"
                onClick={async () => {
                  await ackAlert(activeAlerts[0].id);
                  loadAlerts();
                }}
                className="px-2 py-0.5 rounded border border-[#78350F] hover:bg-white/10 cursor-pointer"
              >
                OK
              </button>
            </div>
          </div>
        )}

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

          {activeTab === 'memory' && <MemoryProactiveView />}

          {activeTab === 'training' && <TrainingView />}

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
              onRequestAnalysis={() => {
                setActiveTab('console');
                handleSendMessage({
                  prompt:
                    'Ejecuta un diagnóstico completo de la telemetría local (CPU, RAM, disco y procesos) e indica si existen cuellos de botella.',
                });
              }}
            />
          )}

          {activeTab === 'workspace' && (
            <WorkspaceView
              onAnalyzeFile={(filePath) => {
                setActiveTab('console');
                handleSendMessage({
                  prompt: `Lee y analiza el archivo "${filePath}" en busca de errores de sintaxis, problemas lógicos o mejoras técnicas concretas.`,
                });
              }}
            />
          )}

          {activeTab === 'audit' && (
            <AuditView entries={auditEntries} loading={auditLoading} onRefresh={fetchAudit} />
          )}
        </main>
      </div>
    </div>
  );
}
