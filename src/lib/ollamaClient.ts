/**
 * Capa de compatibilidad: toda la lógica de razonamiento, tools y seguridad
 * reside ahora en el backend unificado Python (`jasper_local/api/server.py`).
 */
export const DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434';
export const DEFAULT_OLLAMA_MODEL = 'qwen3-vl:8b';

export type { OllamaModelTag } from '../types/jasper.ts';

export {
  downscaleImageForQwen,
  speakWithBrowserTts,
  stopBrowserTts,
} from './jasperApi.ts';

export async function probeLocalOllama(_baseUrl?: string) {
  const { fetchOllamaModels } = await import('./jasperApi.ts');
  const res = await fetchOllamaModels();
  if (!res.online) {
    throw new Error(res.error || 'Ollama local no responde desde el backend Python.');
  }
  return res.models;
}
