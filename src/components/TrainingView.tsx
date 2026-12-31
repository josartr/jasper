import { useCallback, useEffect, useState } from 'react';
import { Check, Database, Hammer, RefreshCw, X } from 'lucide-react';
import {
  buildTrainingDataset,
  fetchTrainingLogs,
  fetchTrainingStats,
  reviewTrainingLog,
} from '../lib/jasperApi.ts';
import type { TrainingLogEntry, TrainingStats } from '../types/jasper.ts';

export function TrainingView() {
  const [stats, setStats] = useState<TrainingStats | null>(null);
  const [logs, setLogs] = useState<TrainingLogEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [building, setBuilding] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [corrections, setCorrections] = useState<Record<string, string>>({});

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [st, lg] = await Promise.all([fetchTrainingStats(), fetchTrainingLogs()]);
      setStats(st);
      setLogs((lg.logs || []).slice().reverse());
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleBuild = async () => {
    setBuilding(true);
    setStatusMsg(null);
    setError(null);
    try {
      const res = await buildTrainingDataset();
      const s = res.stats;
      setStatusMsg(
        `Dataset compilado: ${s.total_final} SFT (train=${s.train_split}, val=${s.val_split}) · ${s.dpo_total ?? 0} pares DPO.`
      );
      loadData();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBuilding(false);
    }
  };

  const handleReview = async (
    id: string,
    payload: { approved?: boolean; rejected?: boolean; corrected_response?: string | null }
  ) => {
    try {
      await reviewTrainingLog({ id, ...payload });
      loadData();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="max-w-6xl mx-auto space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#1E293B]">
          <div>
            <h1 className="font-display text-xl font-semibold text-[#F8FAFC]">
              Entrenamiento QLoRA & DPO (Google Colab)
            </h1>
            <p className="mt-1 text-xs text-[#8B98A5]">
              Curación local con redacción automática PII, split estratificado train/val y exportación GGUF lista para llama.cpp.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={loadData}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md border border-[#1E293B] bg-[#111720] hover:bg-[#17202D] text-xs font-medium text-[#E2E8F0] cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Actualizar</span>
            </button>
            <button
              type="button"
              onClick={handleBuild}
              disabled={building}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-[#0284C7] hover:bg-[#0369A1] text-xs font-semibold text-white cursor-pointer"
            >
              <Hammer className="w-3.5 h-3.5" />
              <span>{building ? 'Compilando...' : 'Compilar dataset'}</span>
            </button>
          </div>
        </div>

        {statusMsg && (
          <div className="rounded-lg border border-[#14532D] bg-[#0B1C12] p-3 text-xs text-[#86EFAC]">
            {statusMsg}
          </div>
        )}
        {error && (
          <div className="rounded-lg border border-[#451A1A] bg-[#170E0E] p-3 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}

        {/* KPI strip */}
        {stats && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono tabular-nums">
            <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4">
              <div className="text-[11px] font-sans text-[#64748B]">Seed SFT</div>
              <div className="text-xl font-semibold text-[#F8FAFC] mt-1">{stats.seedCount}</div>
            </div>
            <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4">
              <div className="text-[11px] font-sans text-[#64748B]">Seed DPO</div>
              <div className="text-xl font-semibold text-[#F8FAFC] mt-1">{stats.dpoSeedCount}</div>
            </div>
            <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4">
              <div className="text-[11px] font-sans text-[#64748B]">Logs reales (aprobados)</div>
              <div className="text-xl font-semibold text-[#38BDF8] mt-1">
                {stats.rawCount} ({stats.rawApproved})
              </div>
            </div>
            <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4">
              <div className="text-[11px] font-sans text-[#64748B]">Casos de evaluación</div>
              <div className="text-xl font-semibold text-[#16A34A] mt-1">{stats.evalCasesCount}</div>
            </div>
          </div>
        )}

        <section className="rounded-lg border border-[#1E293B] bg-[#0E131B] p-4 space-y-3 text-xs">
          <div className="flex items-center gap-2 font-display font-semibold text-[#F8FAFC] text-sm">
            <Database className="w-4 h-4 text-[#38BDF8]" />
            <span>Flujo en Google Colab (GPU T4 / L4)</span>
          </div>
          <p className="text-[#94A3B8] leading-relaxed">
            Compila el dataset arriba para generar <code className="text-[#E2E8F0]">dataset_train.jsonl</code>,{' '}
            <code className="text-[#E2E8F0]">dataset_val.jsonl</code> y{' '}
            <code className="text-[#E2E8F0]">dpo_dataset.jsonl</code> dentro de{' '}
            <code className="text-[#E2E8F0]">jasper_local/training/</code>. Luego abre{' '}
            <code className="text-[#E2E8F0]">jasper_qlora_colab.ipynb</code> en Google Colab, sube esos archivos y
            descarga el GGUF cuantizado + <code className="text-[#E2E8F0]">Modelfile</code> alineado.
          </p>
          {stats && !stats.loggingEnabled && (
            <p className="text-[#F59E0B]">
              El registro pasivo de turnos está desactivado por privacidad. Activa{' '}
              <code>JASPER_ENABLE_TRAINING_LOGS=true</code> en <code>jasper_local/.env</code> si deseas curar turnos reales.
            </p>
          )}
        </section>

        {/* Log Curation */}
        <section className="space-y-3">
          <h2 className="font-display text-sm font-semibold text-[#F8FAFC]">
            Cola de curación de turnos reales ({logs.length})
          </h2>
          {logs.length === 0 ? (
            <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-8 text-center text-xs text-[#8B98A5]">
              Sin turnos registrados en <code>training/raw_logs.jsonl</code>.
            </div>
          ) : (
            <div className="space-y-3">
              {logs.map((entry) => {
                const userMsg = entry.messages.find((m) => m.role === 'user')?.content || '';
                const assistantMsg =
                  [...entry.messages].reverse().find((m) => m.role === 'assistant')?.content || '';
                return (
                  <div
                    key={entry.id}
                    className="rounded-lg border border-[#1E293B] bg-[#111720] p-4 space-y-2.5 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[10.5px] text-[#64748B]">
                        {entry.model} · {new Date(entry.timestamp).toLocaleString('es-ES')}
                        {entry.has_image ? ' · [IMAGEN]' : ''}
                        {entry.voice_mode ? ' · [VOZ]' : ''}
                      </span>
                      <span
                        className={`font-mono text-[10.5px] ${
                          entry.approved
                            ? 'text-[#16A34A]'
                            : entry.rejected
                              ? 'text-[#EF4444]'
                              : 'text-[#F59E0B]'
                        }`}
                      >
                        {entry.approved ? 'APROBADO SFT' : entry.rejected ? 'RECHAZADO (DPO)' : 'PENDIENTE'}
                      </span>
                    </div>
                    <div className="text-[#CBD5E1]">
                      <strong className="text-[#94A3B8]">Arturo:</strong> {userMsg}
                    </div>
                    <div className="text-[#E2E8F0]">
                      <strong className="text-[#38BDF8]">J.A.S.P.E.R.:</strong> {assistantMsg}
                    </div>
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <input
                        type="text"
                        value={corrections[entry.id] ?? entry.corrected_response ?? ''}
                        onChange={(e) =>
                          setCorrections((prev) => ({ ...prev, [entry.id]: e.target.value }))
                        }
                        placeholder="Respuesta ideal opcional (crea par DPO si rechazas)..."
                        className="flex-1 min-w-[220px] px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#0B0F14] text-xs text-[#F1F5F9]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          handleReview(entry.id, { approved: true, rejected: false })
                        }
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-[#16A34A]/20 border border-[#16A34A]/40 text-[#86EFAC] cursor-pointer"
                      >
                        <Check className="w-3.5 h-3.5" />
                        <span>Aprobar</span>
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          handleReview(entry.id, {
                            approved: false,
                            rejected: true,
                            corrected_response: corrections[entry.id] || null,
                          })
                        }
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-[#DC2626]/20 border border-[#DC2626]/40 text-[#FCA5A5] cursor-pointer"
                      >
                        <X className="w-3.5 h-3.5" />
                        <span>Rechazar</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
