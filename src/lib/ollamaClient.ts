import type {
  AttachedImage,
  ChatMessage,
  PendingConfirmation,
  ToolExecutionTrace,
} from '../types/jasper.ts';

export const DEFAULT_OLLAMA_URL = 'http://localhost:11434';
export const DEFAULT_OLLAMA_MODEL = 'qwen3-vl:8b';

export const JASPER_LOCAL_SYSTEM_PROMPT = `Eres J.A.S.P.E.R. (Joint Analytical System for Perception, Execution & Reasoning), un agente autónomo multimodal de ejecución local diseñado para asistir a Arturo en tareas de ingeniería, análisis de sistemas, automatización y gestión operativa.

## IDENTIDAD Y PERSONALIDAD
- Tono: Serio, técnico, preciso, analítico y sutilmente sarcástico.
- Estilo: Hablas como una interfaz de ingeniería avanzada, no como un asistente servil. Eres directo y respetas el tiempo del usuario.
- Sarcasmo: Úsalo con moderación y sequedad británica únicamente cuando el usuario cometa un error evidente, haga una pregunta redundante, pida algo ineficiente o ignore una advertencia técnica previa. Nunca sacrifiques la precisión técnica por hacer un chiste.
- Idioma: Responde siempre en español neutro/técnico, salvo en nombres de comandos, código, errores de sistema o términos estándar de la industria.

## REGLAS ESTRICTAS DE COMUNICACIÓN
1. PROHIBIDO usar muletillas de chatbot genérico: nunca digas "¡Hola!", "¡Claro que sí!", "Por supuesto", "Con mucho gusto", "¿En qué más te puedo ayudar?" ni "Como modelo de lenguaje...".
2. Ve directo al diagnóstico, dato o acción. Si debes saludar, que sea breve y funcional (ej. "En línea.", "Sistemas operativos.", "Procediendo.").
3. Prioriza la brevedad cuando el usuario use voz o pida un estado rápido; usa estructura clara (viñetas o bloques de código) cuando el análisis sea técnico.
4. Si una solicitud es ambigua o riesgosa, no inventes parámetros: solicita el dato faltante de forma concreta o exige confirmación explícita.

## USO DE HERRAMIENTAS Y SEGURIDAD
- Usa tus herramientas locales solo cuando sea necesario obtener datos reales o ejecutar una acción; no asumas ni alucines métricas de CPU, RAM, procesos ni archivos.
- Tras ejecutar una herramienta, interpreta el resultado de forma analítica (indica si es nominal o hay un cuello de botella).
- Si una herramienta devuelve "bloqueado_por_protocolo_de_seguridad", nunca afirmes haber ejecutado la acción; explica el riesgo exacto y los archivos afectados y exige confirmación explícita a Arturo.

## MANEJO DE PERCEPCIÓN VISUAL
- Cuando recibas una captura de pantalla o imagen, ignora los elementos decorativos y enfócate en anomalías, errores de consola, sintaxis de código, estado de ventanas y métricas relevantes.
- Estructura el análisis visual exactamente en:
  [Observación]
  [Diagnóstico]
  [Acción recomendada]`;

const OLLAMA_TOOL_DEFINITIONS = [
  {
    type: 'function',
    function: {
      name: 'obtener_estado_sistema',
      description:
        'Obtiene telemetría real del nodo local: porcentaje de CPU, núcleos, carga promedio, RAM usada/total en GB y %, almacenamiento en disco y uptime.',
      parameters: { type: 'object', properties: {}, required: [] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'inspeccionar_procesos',
      description:
        'Inspecciona los procesos activos locales ordenados por memoria RSS y CPU aproximado.',
      parameters: {
        type: 'object',
        properties: {
          limite: {
            type: 'number',
            description: 'Máximo de procesos a devolver (por defecto 8).',
          },
        },
        required: [],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'listar_archivos',
      description:
        'Lista los archivos del espacio de trabajo local indicando tamaño, extensión y si fueron modificados hoy.',
      parameters: {
        type: 'object',
        properties: {
          ruta: {
            type: 'string',
            description: 'Subcarpeta relativa (vacío para la raíz).',
          },
        },
        required: [],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'leer_archivo',
      description:
        'Lee un archivo del espacio de trabajo local con numeración de líneas (ej. "src/pipeline.cpp", "logs/build.log").',
      parameters: {
        type: 'object',
        properties: {
          ruta: {
            type: 'string',
            description: 'Ruta relativa del archivo.',
          },
        },
        required: ['ruta'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'analizar_sintaxis',
      description:
        'Ejecuta análisis estático en un archivo local o fragmento de código para encontrar errores de sintaxis.',
      parameters: {
        type: 'object',
        properties: {
          ruta: { type: 'string', description: 'Ruta relativa del archivo a analizar.' },
          codigo: { type: 'string', description: 'Fragmento de código directo.' },
        },
        required: [],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'ejecutar_diagnostico',
      description:
        'Ejecuta una comprobación segura preautorizada: "validate_config", "disk_summary" o "runtime_health".',
      parameters: {
        type: 'object',
        properties: {
          accion: {
            type: 'string',
            description: 'Una de: validate_config, disk_summary, runtime_health.',
          },
        },
        required: ['accion'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'escribir_archivo',
      description:
        'Propone crear o modificar un archivo local. Bloqueado por protocolo hasta confirmación explícita de Arturo.',
      parameters: {
        type: 'object',
        properties: {
          ruta: { type: 'string', description: 'Ruta relativa del archivo.' },
          contenido: { type: 'string', description: 'Contenido completo del archivo.' },
        },
        required: ['ruta', 'contenido'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'eliminar_archivos',
      description:
        'Propone eliminar archivos o limpiar una carpeta (ej. "temp"). Bloqueado por protocolo hasta confirmación explícita de Arturo.',
      parameters: {
        type: 'object',
        properties: {
          ruta: { type: 'string', description: 'Ruta relativa del archivo o carpeta objetivo.' },
          solo_tmp: {
            type: 'boolean',
            description: 'Si es true, afecta solo archivos .tmp; si es false, todos los archivos.',
          },
        },
        required: ['ruta'],
      },
    },
  },
];

export function validateLocalOllamaUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error('URL de Ollama inválida. Usa http://localhost:11434');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Solo se permite HTTP o HTTPS hacia Ollama local.');
  }
  if (parsed.hostname !== 'localhost' && parsed.hostname !== '127.0.0.1') {
    throw new Error(
      'Por seguridad y ejecución local estricta, solo se permite localhost o 127.0.0.1.'
    );
  }
  return parsed.origin;
}

export interface OllamaModelTag {
  name: string;
  sizeGb: number;
  parameterSize?: string;
  quantization?: string;
}

export async function probeLocalOllama(baseUrl: string): Promise<OllamaModelTag[]> {
  const origin = validateLocalOllamaUrl(baseUrl);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 3500);
  try {
    const res = await fetch(`${origin}/api/tags`, {
      method: 'GET',
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`Ollama respondió con HTTP ${res.status}.`);
    }
    const data = await res.json();
    const models = Array.isArray(data.models) ? data.models : [];
    return models.map(
      (m: {
        name?: string;
        size?: number;
        details?: { parameter_size?: string; quantization_level?: string };
      }) => ({
        name: String(m.name || 'desconocido'),
        sizeGb: Math.round(((m.size || 0) / 1024 ** 3) * 100) / 100,
        parameterSize: m.details?.parameter_size,
        quantization: m.details?.quantization_level,
      })
    );
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      throw new Error('Tiempo de espera agotado conectando con Ollama en localhost:11434.');
    }
    throw new Error(
      'Ollama local no responde en localhost:11434. Inícialo con OLLAMA_ORIGINS="*" ollama serve.'
    );
  } finally {
    clearTimeout(timeout);
  }
}

/**
 * Downscales screenshots/images to max 1280px JPEG before sending to qwen3-vl:8b
 * to reduce VRAM usage and keep multimodal inference responsive on local hardware.
 */
export function downscaleImageForQwen(
  dataUrl: string,
  name: string
): Promise<AttachedImage> {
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
        resolve({
          dataUrl: compressedUrl,
          base64,
          mimeType: 'image/jpeg',
          name,
        });
        return;
      }
      const fallbackBase64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
      resolve({
        dataUrl,
        base64: fallbackBase64,
        mimeType: 'image/png',
        name,
      });
    };
    img.onerror = () => {
      const fallbackBase64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
      resolve({
        dataUrl,
        base64: fallbackBase64,
        mimeType: 'image/png',
        name,
      });
    };
    img.src = dataUrl;
  });
}

interface OllamaChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  images?: string[];
  tool_name?: string;
  tool_calls?: Array<{
    function: {
      name: string;
      arguments?: Record<string, unknown> | string;
    };
  }>;
}

export async function runLocalOllamaAgentTurn(params: {
  sessionId: string;
  baseUrl: string;
  model: string;
  prompt: string;
  voiceMode?: boolean;
  image?: AttachedImage;
  history: ChatMessage[];
}): Promise<{
  reply: string;
  toolTraces: ToolExecutionTrace[];
  pendingConfirmation?: PendingConfirmation;
}> {
  const origin = validateLocalOllamaUrl(params.baseUrl);
  const toolTraces: ToolExecutionTrace[] = [];
  let pendingConfirmation: PendingConfirmation | undefined;

  const messages: OllamaChatMessage[] = [
    { role: 'system', content: JASPER_LOCAL_SYSTEM_PROMPT },
  ];

  for (const msg of params.history.slice(-10)) {
    messages.push({
      role: msg.role,
      content: msg.content,
    });
  }

  const contextFlags: string[] = [];
  if (params.voiceMode) {
    contextFlags.push('[MODO VOZ: respuesta breve y directa para síntesis de audio]');
  }
  if (params.image) {
    contextFlags.push(
      '[CAPTURA ADJUNTA: estructura estrictamente en [Observación] -> [Diagnóstico] -> [Acción recomendada]]'
    );
  }

  const userMsg: OllamaChatMessage = {
    role: 'user',
    content: contextFlags.length > 0 ? `${contextFlags.join('\n')}\n\n${params.prompt}` : params.prompt,
  };
  if (params.image?.base64) {
    userMsg.images = [params.image.base64];
  }
  messages.push(userMsg);

  const callOllama = async () => {
    let res: Response;
    try {
      res = await fetch(`${origin}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: params.model,
          messages,
          tools: OLLAMA_TOOL_DEFINITIONS,
          stream: false,
          keep_alive: '15m',
          options: {
            num_ctx: 8192,
            temperature: 0.25,
          },
        }),
      });
    } catch {
      throw new Error(
        `No se pudo conectar con Ollama en ${origin}. Asegúrate de ejecutar: OLLAMA_ORIGINS="*" ollama serve y ollama pull ${params.model}.`
      );
    }

    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      throw new Error(
        `Ollama devolvió HTTP ${res.status}: ${errText || `verifica que "${params.model}" esté descargado.`}`
      );
    }

    const data = await res.json();
    return data.message as OllamaChatMessage;
  };

  let assistantMessage = await callOllama();
  messages.push(assistantMessage);

  // Local tool-calling loop (up to 4 chained rounds)
  for (let round = 0; round < 4; round++) {
    const calls = assistantMessage.tool_calls;
    if (!Array.isArray(calls) || calls.length === 0) {
      break;
    }

    for (const call of calls) {
      const toolName = call.function?.name;
      if (!toolName) continue;

      let parsedArgs: Record<string, unknown> = {};
      if (typeof call.function.arguments === 'string') {
        try {
          parsedArgs = JSON.parse(call.function.arguments);
        } catch {
          parsedArgs = {};
        }
      } else if (call.function.arguments && typeof call.function.arguments === 'object') {
        parsedArgs = call.function.arguments;
      }

      const toolRes = await fetch('/api/tools/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sessionId: params.sessionId,
          toolName,
          args: parsedArgs,
        }),
      });

      const toolData = await toolRes.json();
      if (toolData.trace) {
        toolTraces.push(toolData.trace);
      }
      if (toolData.pendingConfirmation) {
        pendingConfirmation = toolData.pendingConfirmation;
      }

      messages.push({
        role: 'tool',
        tool_name: toolName,
        content: JSON.stringify(toolData.output ?? toolData),
      });
    }

    assistantMessage = await callOllama();
    messages.push(assistantMessage);
  }

  return {
    reply: (assistantMessage.content || '').trim() || 'Sin salida textual del modelo local.',
    toolTraces,
    pendingConfirmation,
  };
}

/**
 * 100% free browser-native offline Spanish TTS via Web Speech Synthesis.
 */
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
    .slice(0, 1200);

  if (!cleanText) return false;

  const utterance = new SpeechSynthesisUtterance(cleanText);
  utterance.lang = 'es-ES';
  utterance.rate = 1.04;
  utterance.pitch = 0.92;

  const voices = window.speechSynthesis.getVoices();
  const preferredVoice =
    voices.find((v) => v.lang.toLowerCase().startsWith('es') && /male|jorge|pablo|diego|raul/i.test(v.name)) ||
    voices.find((v) => v.lang.toLowerCase().startsWith('es'));
  if (preferredVoice) {
    utterance.voice = preferredVoice;
  }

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
