import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  ImagePlus,
  Loader2,
  Mic,
  PlugZap,
  SendHorizontal,
  Square,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { downscaleImageForQwen } from '../lib/llmClient.ts';
import type { AttachedImage, ChatMessage } from '../types/jasper.ts';
import { MarkdownRenderer } from './MarkdownRenderer.tsx';
import { SecurityGateCard } from './SecurityGateCard.tsx';
import { ToolTracePanel } from './ToolTracePanel.tsx';

interface BrowserSpeechRecognitionEvent {
  results: ArrayLike<ArrayLike<{ transcript: string }>>;
}

interface BrowserSpeechRecognition {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

interface ConsoleViewProps {
  messages: ChatMessage[];
  sending: boolean;
  confirmingToken: string | null;
  autoSpeak: boolean;
  llmModel: string;
  llmUrl: string;
  llmStatus: 'checking' | 'online' | 'offline';
  onRetryLlm: () => void;
  onOpenPythonSetup: () => void;
  onToggleAutoSpeak: () => void;
  onSendMessage: (payload: {
    prompt: string;
    image?: AttachedImage;
    voiceMode?: boolean;
  }) => Promise<void>;
  onConfirmAction: (token: string, approved: boolean) => Promise<void>;
  playingMessageId: string | null;
  onSpeakMessage: (messageId: string, text: string) => void;
  onStopAudio: () => void;
}

const QUICK_DIRECTIVES = [
  {
    title: 'Diagnóstico de telemetría',
    prompt: 'Revisa cómo está mi sistema ahora mismo: CPU, RAM, disco y procesos principales.',
  },
  {
    title: 'Depurar error de compilación',
    prompt:
      'Inspecciona logs/build.log y src/pipeline.cpp para decirme por qué no compila y corrige el problema.',
  },
  {
    title: 'Limpieza con protocolo de seguridad',
    prompt: 'Borra los archivos temporales de la carpeta temp.',
  },
  {
    title: 'Auditoría de configuración local',
    prompt: 'Valida config/system.yaml y comprueba la salud del runtime local.',
  },
];

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString('es-ES', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return '';
  }
}

export function ConsoleView({
  messages,
  sending,
  confirmingToken,
  autoSpeak,
  llmModel,
  llmUrl,
  llmStatus,
  onRetryLlm,
  onOpenPythonSetup,
  onToggleAutoSpeak,
  onSendMessage,
  onConfirmAction,
  playingMessageId,
  onSpeakMessage,
  onStopAudio,
}: ConsoleViewProps) {
  const [input, setInput] = useState('');
  const [attachedImage, setAttachedImage] = useState<AttachedImage | null>(null);
  const [captureError, setCaptureError] = useState<string | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [dragOver, setDragOver] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending]);

  const readFileAsImage = (file: File) => {
    setCaptureError(null);
    if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
      setCaptureError('Formato no soportado. Adjunta una imagen PNG, JPEG o WebP.');
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      setCaptureError('La imagen excede el límite de 12 MB.');
      return;
    }
    const reader = new FileReader();
    reader.onload = async () => {
      const dataUrl = String(reader.result || '');
      const optimized = await downscaleImageForQwen(dataUrl, file.name || 'captura.jpg');
      setAttachedImage(optimized);
    };
    reader.readAsDataURL(file);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) readFileAsImage(file);
    e.target.value = '';
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of Array.from(items)) {
      if (item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          readFileAsImage(file);
          return;
        }
      }
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith('image/')) {
      readFileAsImage(file);
    }
  };

  const handleCaptureScreen = async () => {
    setCaptureError(null);
    if (!navigator.mediaDevices?.getDisplayMedia) {
      setCaptureError(
        'Captura de pantalla no disponible en este navegador. Adjunta o pega una captura con Ctrl+V.'
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: 5 },
        audio: false,
      });
      const video = document.createElement('video');
      video.srcObject = stream;
      video.muted = true;
      await video.play();
      await new Promise((resolve) => setTimeout(resolve, 180));

      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth || 1280;
      canvas.height = video.videoHeight || 720;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      }
      stream.getTracks().forEach((t) => t.stop());

      const rawUrl = canvas.toDataURL('image/png');
      const optimized = await downscaleImageForQwen(
        rawUrl,
        `pantalla-${new Date().toISOString().slice(11, 19).replace(/:/g, '')}.jpg`
      );
      setAttachedImage(optimized);
    } catch {
      setCaptureError(
        'Captura cancelada o restringida por el entorno. Puedes adjuntar un archivo o pegar una captura con Ctrl+V.'
      );
    }
  };

  const handleVoiceToggle = () => {
    setCaptureError(null);
    if (isRecording) {
      recognitionRef.current?.stop();
      setIsRecording(false);
      return;
    }

    const win = window as unknown as {
      SpeechRecognition?: new () => BrowserSpeechRecognition;
      webkitSpeechRecognition?: new () => BrowserSpeechRecognition;
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;

    if (!SpeechRec) {
      setCaptureError(
        'Reconocimiento de voz nativo no soportado en este navegador. Usa Chrome/Edge o el script Python local.'
      );
      return;
    }

    const recognition = new SpeechRec();
    recognition.lang = 'es-ES';
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onresult = async (event) => {
      const transcript = String(event.results?.[0]?.[0]?.transcript || '').trim();
      setIsRecording(false);
      if (transcript) {
        const imgToSend = attachedImage || undefined;
        setAttachedImage(null);
        await onSendMessage({
          prompt: transcript,
          image: imgToSend,
          voiceMode: true,
        });
      }
    };

    recognition.onerror = (ev) => {
      setIsRecording(false);
      setCaptureError(`Dictado interrumpido (${ev.error}). Verifica el permiso del micrófono.`);
    };

    recognition.onend = () => {
      setIsRecording(false);
    };

    recognitionRef.current = recognition;
    setIsRecording(true);
    recognition.start();
  };

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (sending) return;
    const trimmed = input.trim();
    if (!trimmed && !attachedImage) return;

    const img = attachedImage || undefined;
    setInput('');
    setAttachedImage(null);
    setCaptureError(null);

    await onSendMessage({
      prompt:
        trimmed ||
        'Analiza esta captura de pantalla y entrega diagnóstico técnico y acción recomendada.',
      image: img,
      voiceMode: false,
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div
      className="flex flex-col h-full min-h-0"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      {/* Conversation Viewport */}
      <div className="flex-1 overflow-y-auto px-6 py-6">
        <div className="max-w-4xl mx-auto space-y-6">
          {llmStatus === 'offline' && (
            <div className="rounded-lg border border-[#3B2A1A] bg-[#14110E] p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1 max-w-2xl">
                <div className="text-xs font-display font-semibold text-[#F59E0B]">
                  Servidor local llama-server no detectado en {llmUrl}
                </div>
                <p className="text-xs leading-relaxed text-[#CBD5E1]">
                  Esta aplicación opera 100% local y sin Ollama. Ejecuta{' '}
                  <code className="font-mono text-[#F8FAFC]">python setup_runtime.py</code>, copia tu{' '}
                  <code className="font-mono text-[#F8FAFC]">.gguf</code> en{' '}
                  <code className="font-mono text-[#F8FAFC]">jasper_local/models/</code> y arranca{' '}
                  <code className="font-mono text-[#F8FAFC]">python main.py --modo web</code>.
                </p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={onRetryLlm}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[#334155] bg-[#161E29] hover:bg-[#1E293B] text-xs font-medium text-[#E2E8F0] transition-colors whitespace-nowrap cursor-pointer"
                >
                  <PlugZap className="w-3.5 h-3.5 text-[#38BDF8]" />
                  <span>Reconectar</span>
                </button>
                <button
                  type="button"
                  onClick={onOpenPythonSetup}
                  className="px-3 py-1.5 rounded-md bg-[#0284C7] hover:bg-[#0369A1] text-xs font-semibold text-white transition-colors whitespace-nowrap cursor-pointer"
                >
                  Abrir Motor · llama.cpp
                </button>
              </div>
            </div>
          )}

          {messages.length === 0 ? (
            <div className="py-6 space-y-8">
              <div className="space-y-2.5 max-w-2xl">
                <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[#F8FAFC] text-balance">
                  En línea. Ejecución local a costo cero.
                </h1>
                <p className="text-sm sm:text-[15px] leading-relaxed text-[#94A3B8]">
                  Inferencia multimodal directa con <span className="font-mono text-[#CBD5E1]">llama.cpp</span> (<span className="font-mono text-[#CBD5E1]">{llmModel}</span>), sin Ollama, voz offline, telemetría del nodo local y confirmación obligatoria antes de acciones destructivas.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {QUICK_DIRECTIVES.map((item) => (
                  <button
                    key={item.title}
                    type="button"
                    disabled={sending}
                    onClick={() => onSendMessage({ prompt: item.prompt })}
                    className="group text-left p-4 rounded-lg border border-[#1E293B] bg-[#111720] hover:border-[#334155] hover:bg-[#151D28] transition-colors cursor-pointer"
                  >
                    <div className="font-display text-sm font-semibold text-[#F1F5F9] group-hover:text-[#38BDF8] transition-colors">
                      {item.title}
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-[#8B98A5]">
                      {item.prompt}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-6 pb-4">
              {messages.map((msg) => {
                const isUser = msg.role === 'user';
                const isPlaying = playingMessageId === msg.id;

                return (
                  <article
                    key={msg.id}
                    className={`rounded-lg border p-5 ${
                      isUser
                        ? 'border-[#1E293B] bg-[#10161F]'
                        : msg.error
                          ? 'border-[#451A1A] bg-[#170E0E]'
                          : 'border-[#1E293B] bg-[#111720]'
                    }`}
                  >
                    <header className="flex items-center justify-between gap-4 pb-3 mb-3 border-b border-[#1A2230]">
                      <div className="flex items-center gap-2 text-xs">
                        <span
                          className={`font-display font-semibold ${
                            isUser ? 'text-[#CBD5E1]' : 'text-[#38BDF8]'
                          }`}
                        >
                          {isUser ? 'Arturo' : 'J.A.S.P.E.R.'}
                        </span>
                        <span aria-hidden="true" className="text-[#475569]">·</span>
                        <span className="font-mono tabular-nums text-[#64748B]">
                          {formatTime(msg.timestamp)}
                        </span>
                        {msg.voiceInput && (
                          <>
                            <span aria-hidden="true" className="text-[#475569]">·</span>
                            <span className="text-[#94A3B8]">Voz local</span>
                          </>
                        )}
                        {msg.image && (
                          <>
                            <span aria-hidden="true" className="text-[#475569]">·</span>
                            <span className="text-[#94A3B8]">Percepción visual</span>
                          </>
                        )}
                      </div>

                      {!isUser && !msg.error && (
                        <button
                          type="button"
                          onClick={() =>
                            isPlaying ? onStopAudio() : onSpeakMessage(msg.id, msg.content)
                          }
                          className="inline-flex items-center gap-1.5 text-xs text-[#94A3B8] hover:text-[#E2E8F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                        >
                          {isPlaying ? (
                            <Square className="w-3.5 h-3.5 text-[#38BDF8]" />
                          ) : (
                            <Volume2 className="w-3.5 h-3.5" />
                          )}
                          <span>{isPlaying ? 'Detener' : 'Escuchar'}</span>
                        </button>
                      )}
                    </header>

                    {msg.image && (
                      <div className="mb-3.5">
                        <div className="inline-block rounded border border-[#1E293B] bg-[#090D12] overflow-hidden max-w-md">
                          <img
                            src={msg.image.dataUrl}
                            alt={msg.image.name}
                            referrerPolicy="no-referrer"
                            className="max-h-64 w-auto object-contain"
                          />
                          <div className="px-3 py-1.5 border-t border-[#1E293B] text-[11px] font-mono text-[#8B98A5] truncate">
                            {msg.image.name}
                          </div>
                        </div>
                      </div>
                    )}

                    {msg.toolTraces && msg.toolTraces.length > 0 && (
                      <ToolTracePanel traces={msg.toolTraces} />
                    )}

                    <MarkdownRenderer content={msg.content} />

                    {msg.pendingConfirmation && (
                      <SecurityGateCard
                        confirmation={msg.pendingConfirmation}
                        busy={confirmingToken === msg.pendingConfirmation.token}
                        onDecision={onConfirmAction}
                      />
                    )}
                  </article>
                );
              })}

              {sending && (
                <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-5">
                  <div className="flex items-center gap-2.5 text-sm text-[#94A3B8]">
                    <Loader2 className="w-4 h-4 animate-spin text-[#38BDF8]" />
                    <span>Inferencia local en curso con {llmModel}...</span>
                  </div>
                </div>
              )}

              <div ref={bottomRef} />
            </div>
          )}
        </div>
      </div>

      {/* Multimodal Command Composer */}
      <div className="border-t border-[#1E293B] bg-[#0D1219] px-6 py-4">
        <form onSubmit={handleSubmit} className="max-w-4xl mx-auto space-y-3">
          {captureError && (
            <div className="flex items-center justify-between gap-3 px-3.5 py-2 rounded-md border border-[#451A1A] bg-[#170E0E] text-xs text-[#FCA5A5]">
              <span>{captureError}</span>
              <button
                type="button"
                onClick={() => setCaptureError(null)}
                className="text-[#94A3B8] hover:text-white cursor-pointer"
                aria-label="Cerrar aviso"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {attachedImage && (
            <div className="flex items-center justify-between gap-3 p-2.5 rounded-lg border border-[#1E293B] bg-[#111720]">
              <div className="flex items-center gap-3 min-w-0">
                <img
                  src={attachedImage.dataUrl}
                  alt={attachedImage.name}
                  referrerPolicy="no-referrer"
                  className="w-12 h-12 rounded object-cover border border-[#1E293B] bg-[#090D12] shrink-0"
                />
                <div className="min-w-0">
                  <p className="text-xs font-medium text-[#E2E8F0] truncate">
                    {attachedImage.name}
                  </p>
                  <p className="text-[11px] font-mono text-[#64748B]">
                    Optimizada a máx. 1280px JPEG para {llmModel}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setAttachedImage(null)}
                className="p-1.5 rounded text-[#94A3B8] hover:text-white hover:bg-[#1E293B] transition-colors cursor-pointer"
                aria-label="Quitar imagen adjunta"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          <div
            className={`rounded-lg border transition-colors ${
              dragOver
                ? 'border-[#38BDF8] bg-[#131C28]'
                : 'border-[#1E293B] bg-[#111720] focus-within:border-[#334155]'
            }`}
          >
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              onPaste={handlePaste}
              rows={2}
              placeholder="Escribe una orden técnica para llama-server local, pega una captura con Ctrl+V o arrastra una imagen..."
              className="w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-sm text-[#F1F5F9] placeholder:text-[#64748B] focus:outline-none"
            />

            <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2.5 border-t border-[#1A2230]">
              <div className="flex flex-wrap items-center gap-1.5">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  onChange={handleFileChange}
                  className="hidden"
                />

                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium text-[#CBD5E1] hover:text-white hover:bg-[#1A2332] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <ImagePlus className="w-3.5 h-3.5" />
                  <span>Adjuntar imagen</span>
                </button>

                <button
                  type="button"
                  onClick={handleCaptureScreen}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium text-[#CBD5E1] hover:text-white hover:bg-[#1A2332] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Capturar pantalla</span>
                </button>

                <button
                  type="button"
                  onClick={handleVoiceToggle}
                  disabled={sending}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isRecording
                      ? 'bg-[#DC2626] text-white'
                      : 'text-[#CBD5E1] hover:text-white hover:bg-[#1A2332]'
                  }`}
                >
                  {isRecording ? <Square className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                  <span>{isRecording ? 'Detener dictado' : 'Dictar'}</span>
                </button>

                <button
                  type="button"
                  onClick={onToggleAutoSpeak}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    autoSpeak
                      ? 'bg-[#172638] text-[#38BDF8]'
                      : 'text-[#94A3B8] hover:text-white hover:bg-[#1A2332]'
                  }`}
                >
                  {autoSpeak ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
                  <span>{autoSpeak ? 'Voz local activa' : 'Solo texto'}</span>
                </button>
              </div>

              <button
                type="submit"
                disabled={sending || (!input.trim() && !attachedImage)}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-md text-xs font-semibold bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-45 disabled:hover:bg-[#0284C7] text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <SendHorizontal className="w-3.5 h-3.5" />
                <span>Enviar</span>
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
