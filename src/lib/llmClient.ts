/**
 * Helpers del cliente LLM local (llama.cpp / OpenAI-compatible vía backend FastAPI).
 */
export const DEFAULT_LLM_URL = 'http://127.0.0.1:8080';
export const DEFAULT_LLM_MODEL = 'jasper-qwen3-vl';

export type { LLMModelTag } from '../types/jasper.ts';

export {
  downscaleImageForQwen,
  speakWithBrowserTts,
  stopBrowserTts,
} from './jasperApi.ts';

export async function probeLocalLLM(_baseUrl?: string) {
  const { fetchLLMModels } = await import('./jasperApi.ts');
  const res = await fetchLLMModels();
  if (!res.online) {
    throw new Error(res.error || 'El servidor local llama-server no responde desde el backend Python.');
  }
  return res.models;
}
