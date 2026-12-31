import type {
  AgentStreamEvent,
  AttachedImage,
  BackendHealth,
  MemoryFact,
  OllamaModelTag,
  ProactiveAlert,
  ReminderItem,
  TrainingLogEntry,
  TrainingStats,
} from '../types/jasper.ts';

const TOKEN_STORAGE_KEY = 'jasper_api_token_v2';

export function getStoredApiToken(): string {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

export function setStoredApiToken(token: string): void {
  try {
    if (token.trim()) {
      localStorage.setItem(TOKEN_STORAGE_KEY, token.trim());
    } else {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage error
  }
}

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = getStoredApiToken();
  return token ? { ...extra, 'X-Jasper-Token': token } : { ...extra };
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = authHeaders({
    ...(init.body ? { 'Content-Type': 'application/json' } : {}),
    ...((init.headers as Record<string, string>) || {}),
  });
  const res = await fetch(path, { ...init, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.error || `Error HTTP ${res.status}`);
  }
  return data as T;
}

export async function fetchBackendHealth(): Promise<BackendHealth> {
  return apiFetch<BackendHealth>('/api/health');
}

export async function fetchOllamaModels(): Promise<{
  online: boolean;
  host: string;
  models: OllamaModelTag[];
  error?: string;
}> {
  return apiFetch('/api/ollama/models');
}

export async function streamChatTurn(params: {
  sessionId: string;
  prompt: string;
  voiceMode?: boolean;
  image?: AttachedImage;
  model?: string;
  onEvent: (event: AgentStreamEvent) => void;
}): Promise<void> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      session_id: params.sessionId,
      prompt: params.prompt,
      voice_mode: Boolean(params.voiceMode),
      image_base64: params.image?.base64 || null,
      model: params.model || null,
    }),
  });

  if (!res.ok || !res.body) {
    const errText = await res.text().catch(() => '');
    throw new Error(errText || `Fallo en streaming HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split('\n\n');
    buffer = chunks.pop() || '';
    for (const chunk of chunks) {
      const line = chunk
        .split('\n')
        .find((l) => l.startsWith('data: '));
      if (!line) continue;
      try {
        const parsed = JSON.parse(line.slice(6)) as AgentStreamEvent;
        params.onEvent(parsed);
      } catch {
        // Ignore malformed SSE chunk
      }
    }
  }
}

export function openJasperWebSocket(
  sessionId: string,
  onEvent: (event: AgentStreamEvent) => void
): WebSocket | null {
  if (typeof window === 'undefined') return null;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const token = getStoredApiToken();
  const qs = token ? `?token=${encodeURIComponent(token)}` : '';
  const url = `${proto}//${window.location.host}/ws/${encodeURIComponent(sessionId)}${qs}`;
  try {
    const ws = new WebSocket(url);
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(String(ev.data)) as AgentStreamEvent;
        onEvent(data);
      } catch {
        // Ignore non-JSON frame
      }
    };
    return ws;
  } catch {
    return null;
  }
}

// Memory, Reminders, Alerts
export async function fetchMemory(q = ''): Promise<{ facts: MemoryFact[]; episodes: unknown[] }> {
  const qs = q.trim() ? `?q=${encodeURIComponent(q.trim())}` : '';
  return apiFetch(`/api/memory${qs}`);
}

export async function createMemoryFact(payload: {
  content: string;
  category: string;
  key?: string;
}): Promise<MemoryFact> {
  return apiFetch('/api/memory', { method: 'POST', body: JSON.stringify(payload) });
}

export async function deleteMemoryFact(factId: string): Promise<void> {
  await apiFetch(`/api/memory/${encodeURIComponent(factId)}`, { method: 'DELETE' });
}

export async function fetchReminders(): Promise<{ reminders: ReminderItem[] }> {
  return apiFetch('/api/reminders');
}

export async function createReminder(payload: {
  title: string;
  due_at: string;
  details?: string;
}): Promise<ReminderItem> {
  return apiFetch('/api/reminders', { method: 'POST', body: JSON.stringify(payload) });
}

export async function completeReminder(id: string): Promise<void> {
  await apiFetch(`/api/reminders/${encodeURIComponent(id)}/complete`, { method: 'POST' });
}

export async function deleteReminder(id: string): Promise<void> {
  await apiFetch(`/api/reminders/${encodeURIComponent(id)}`, { method: 'DELETE' });
}

export async function fetchAlerts(onlyUnacked = false): Promise<{ alerts: ProactiveAlert[] }> {
  return apiFetch(`/api/alerts?only_unacked=${onlyUnacked ? 'true' : 'false'}`);
}

export async function ackAlert(id: string): Promise<void> {
  await apiFetch(`/api/alerts/${encodeURIComponent(id)}/ack`, { method: 'POST' });
}

// Training curation
export async function fetchTrainingStats(): Promise<TrainingStats> {
  return apiFetch('/api/training/stats');
}

export async function fetchTrainingLogs(): Promise<{ logs: TrainingLogEntry[]; total: number }> {
  return apiFetch('/api/training/logs');
}

export async function reviewTrainingLog(payload: {
  id: string;
  approved?: boolean;
  rejected?: boolean;
  corrected_response?: string | null;
}): Promise<{ updated: TrainingLogEntry }> {
  return apiFetch('/api/training/review', { method: 'POST', body: JSON.stringify(payload) });
}

export async function buildTrainingDataset(): Promise<{ stats: Record<string, number> }> {
  return apiFetch('/api/training/build', { method: 'POST' });
}

/**
 * Downscales screenshots/images to max 1280px JPEG before sending to Python backend / qwen3-vl:8b.
 */
export function downscaleImageForQwen(dataUrl: string, name: string): Promise<AttachedImage> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const maxDim = 1280;
      let { width, height } = img;
      if (width > maxDim || height > maxDim) {
        const ratio = Math.min(maxDim / width, maxDim / height);
        width = Math.max(1, Math.round(width * ratio));
        height = Math.max(1, Math.round(height * ratio));
      }
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(img, 0, 0, width, height);
        const compressedUrl = canvas.toDataURL('image/jpeg', 0.82);
        const base64 = compressedUrl.split(',')[1] || '';
        resolve({ dataUrl: compressedUrl, base64, mimeType: 'image/jpeg', name });
        return;
      }
      const fallbackBase64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
      resolve({ dataUrl, base64: fallbackBase64, mimeType: 'image/png', name });
    };
    img.onerror = () => {
      const fallbackBase64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
      resolve({ dataUrl, base64: fallbackBase64, mimeType: 'image/png', name });
    };
    img.src = dataUrl;
  });
}

export function speakWithBrowserTts(
  text: string,
  callbacks: { onStart?: () => void; onEnd?: () => void }
): boolean {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    return false;
  }
  window.speechSynthesis.cancel();
  const cleanText = text
    .replace(/```[\s\S]*?```/g, ' Código disponible en consola. ')
    .replace(/[#*_`>[\]]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 1400);

  if (!cleanText) return false;
  const utterance = new SpeechSynthesisUtterance(cleanText);
  utterance.lang = 'es-ES';
  utterance.rate = 1.04;
  utterance.pitch = 0.92;
  const voices = window.speechSynthesis.getVoices();
  const preferredVoice =
    voices.find(
      (v) => v.lang.toLowerCase().startsWith('es') && /male|jorge|pablo|diego|raul/i.test(v.name)
    ) || voices.find((v) => v.lang.toLowerCase().startsWith('es'));
  if (preferredVoice) utterance.voice = preferredVoice;
  utterance.onstart = () => callbacks.onStart?.();
  utterance.onend = () => callbacks.onEnd?.();
  utterance.onerror = () => callbacks.onEnd?.();
  window.speechSynthesis.speak(utterance);
  return true;
}

export function stopBrowserTts(): void {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
}
