import React, { useCallback, useEffect, useState } from 'react';
import { Bell, Brain, CheckCircle2, Plus, RefreshCw, Search, Trash2 } from 'lucide-react';
import {
  ackAlert,
  completeReminder,
  createMemoryFact,
  createReminder,
  deleteMemoryFact,
  deleteReminder,
  fetchAlerts,
  fetchMemory,
  fetchReminders,
} from '../lib/jasperApi.ts';
import type { MemoryFact, ProactiveAlert, ReminderItem } from '../types/jasper.ts';

const SEVERITY_STYLE: Record<ProactiveAlert['severity'], string> = {
  critical: 'border-[#7F1D1D] bg-[#1F0F0F] text-[#FCA5A5]',
  warning: 'border-[#78350F] bg-[#1B140C] text-[#FCD34D]',
  info: 'border-[#1E3A5F] bg-[#0F1926] text-[#93C5FD]',
};

export function MemoryProactiveView() {
  const [facts, setFacts] = useState<MemoryFact[]>([]);
  const [reminders, setReminders] = useState<ReminderItem[]>([]);
  const [alerts, setAlerts] = useState<ProactiveAlert[]>([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [newFact, setNewFact] = useState('');
  const [newCategory, setNewCategory] = useState('proyecto');
  const [newKey, setNewKey] = useState('');

  const [remTitle, setRemTitle] = useState('');
  const [remDue, setRemDue] = useState(() => {
    const d = new Date(Date.now() + 60 * 60 * 1000);
    return d.toISOString().slice(0, 16);
  });
  const [remDetails, setRemDetails] = useState('');

  const loadAll = useCallback(async (search = '') => {
    setLoading(true);
    setError(null);
    try {
      const [memRes, remRes, alertRes] = await Promise.all([
        fetchMemory(search),
        fetchReminders(),
        fetchAlerts(false),
      ]);
      setFacts(memRes.facts || []);
      setReminders(remRes.reminders || []);
      setAlerts(alertRes.alerts || []);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleAddFact = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newFact.trim()) return;
    setError(null);
    try {
      await createMemoryFact({
        content: newFact.trim(),
        category: newCategory.trim() || 'general',
        key: newKey.trim(),
      });
      setNewFact('');
      setNewKey('');
      loadAll(query);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleAddReminder = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!remTitle.trim() || !remDue.trim()) return;
    setError(null);
    try {
      const dueIso = remDue.endsWith('Z') ? remDue : new Date(remDue).toISOString();
      await createReminder({
        title: remTitle.trim(),
        due_at: dueIso,
        details: remDetails.trim(),
      });
      setRemTitle('');
      setRemDetails('');
      loadAll(query);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="max-w-6xl mx-auto space-y-8">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#1E293B]">
          <div>
            <h1 className="font-display text-xl font-semibold text-[#F8FAFC]">
              Memoria semántica y vigilancia proactiva
            </h1>
            <p className="mt-1 text-xs text-[#8B98A5]">
              Hechos persistentes (SQLite FTS5 + embeddings locales opcionales), recordatorios y alertas emitidas por el daemon.
            </p>
          </div>
          <button
            type="button"
            onClick={() => loadAll(query)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md border border-[#1E293B] bg-[#111720] hover:bg-[#17202D] text-xs font-medium text-[#E2E8F0] cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Actualizar</span>
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-[#451A1A] bg-[#170E0E] p-3 text-xs text-[#FCA5A5]">
            {error}
          </div>
        )}

        {/* Active Proactive Alerts */}
        <section className="space-y-3">
          <div className="flex items-center gap-2 text-sm font-display font-semibold text-[#F8FAFC]">
            <Bell className="w-4 h-4 text-[#F59E0B]" />
            <span>Alertas proactivas ({alerts.filter((a) => !a.acknowledged).length} activas)</span>
          </div>
          {alerts.length === 0 ? (
            <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4 text-xs text-[#8B98A5]">
              Sin anomalías ni alertas registradas por el daemon proactivo.
            </div>
          ) : (
            <div className="space-y-2">
              {alerts.slice(0, 10).map((alert) => (
                <div
                  key={alert.id}
                  className={`rounded-lg border p-3 flex flex-wrap items-center justify-between gap-3 text-xs ${
                    alert.acknowledged
                      ? 'border-[#1E293B] bg-[#0F141B] text-[#64748B]'
                      : SEVERITY_STYLE[alert.severity] || SEVERITY_STYLE.info
                  }`}
                >
                  <div className="space-y-0.5">
                    <div className="font-mono text-[10.5px] uppercase opacity-80">
                      {alert.source} · {alert.severity} · {new Date(alert.created_at).toLocaleString('es-ES')}
                    </div>
                    <p>{alert.message}</p>
                  </div>
                  {!alert.acknowledged && (
                    <button
                      type="button"
                      onClick={async () => {
                        await ackAlert(alert.id);
                        loadAll(query);
                      }}
                      className="px-3 py-1.5 rounded border border-current/30 text-[11px] font-medium hover:bg-white/10 cursor-pointer"
                    >
                      Reconocer
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Long-term semantic memory */}
          <section className="rounded-lg border border-[#1E293B] bg-[#0E131B] p-4 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-display font-semibold text-[#F8FAFC]">
                <Brain className="w-4 h-4 text-[#38BDF8]" />
                <span>Memoria a largo plazo ({facts.length})</span>
              </div>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                loadAll(query);
              }}
              className="relative"
            >
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Buscar en memoria híbrida (FTS5 + embeddings)..."
                className="w-full pl-8 pr-3 py-2 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9] placeholder:text-[#64748B]"
              />
            </form>

            <form onSubmit={handleAddFact} className="space-y-2 border-t border-[#1E293B] pt-3">
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value)}
                  placeholder="Categoría (proyecto, entorno)"
                  className="px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9]"
                />
                <input
                  type="text"
                  value={newKey}
                  onChange={(e) => setNewKey(e.target.value)}
                  placeholder="Clave opcional"
                  className="px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9]"
                />
              </div>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newFact}
                  onChange={(e) => setNewFact(e.target.value)}
                  placeholder="Hecho o preferencia a recordar..."
                  className="flex-1 px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9]"
                />
                <button
                  type="submit"
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-[#0284C7] hover:bg-[#0369A1] text-xs font-medium text-white cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Guardar</span>
                </button>
              </div>
            </form>

            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {facts.map((fact) => (
                <div
                  key={fact.id}
                  className="rounded-md border border-[#1E293B] bg-[#111720] p-3 flex items-start justify-between gap-2 text-xs"
                >
                  <div className="space-y-1">
                    <div className="font-mono text-[10.5px] text-[#38BDF8]">
                      [{fact.category}{fact.key ? `:${fact.key}` : ''}]
                    </div>
                    <p className="text-[#E2E8F0] leading-relaxed">{fact.content}</p>
                  </div>
                  <button
                    type="button"
                    onClick={async () => {
                      await deleteMemoryFact(fact.id);
                      loadAll(query);
                    }}
                    className="p-1 text-[#64748B] hover:text-[#EF4444] cursor-pointer"
                    aria-label="Eliminar hecho"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
              {facts.length === 0 && (
                <p className="text-xs text-[#64748B] py-4 text-center">
                  Sin hechos almacenados todavía.
                </p>
              )}
            </div>
          </section>

          {/* Reminders */}
          <section className="rounded-lg border border-[#1E293B] bg-[#0E131B] p-4 space-y-4">
            <div className="flex items-center gap-2 text-sm font-display font-semibold text-[#F8FAFC]">
              <CheckCircle2 className="w-4 h-4 text-[#16A34A]" />
              <span>Recordatorios programados ({reminders.length})</span>
            </div>

            <form onSubmit={handleAddReminder} className="space-y-2">
              <input
                type="text"
                value={remTitle}
                onChange={(e) => setRemTitle(e.target.value)}
                placeholder="Título del recordatorio..."
                className="w-full px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9]"
              />
              <div className="flex flex-wrap gap-2">
                <input
                  type="datetime-local"
                  value={remDue}
                  onChange={(e) => setRemDue(e.target.value)}
                  className="px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9]"
                />
                <input
                  type="text"
                  value={remDetails}
                  onChange={(e) => setRemDetails(e.target.value)}
                  placeholder="Detalles opcionales"
                  className="flex-1 px-3 py-1.5 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9]"
                />
                <button
                  type="submit"
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-md bg-[#0284C7] hover:bg-[#0369A1] text-xs font-medium text-white cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Crear</span>
                </button>
              </div>
            </form>

            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {reminders.map((rem) => (
                <div
                  key={rem.id}
                  className="rounded-md border border-[#1E293B] bg-[#111720] p-3 flex items-start justify-between gap-2 text-xs"
                >
                  <div className="space-y-1">
                    <div className={`font-medium ${rem.status === 'completed' ? 'line-through text-[#64748B]' : 'text-[#F1F5F9]'}`}>
                      {rem.title}
                    </div>
                    <div className="font-mono text-[10.5px] text-[#64748B]">
                      {new Date(rem.due_at).toLocaleString('es-ES')} · {rem.status}
                    </div>
                    {rem.details && <p className="text-[#94A3B8]">{rem.details}</p>}
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {rem.status === 'pending' && (
                      <button
                        type="button"
                        onClick={async () => {
                          await completeReminder(rem.id);
                          loadAll(query);
                        }}
                        className="p-1 text-[#16A34A] hover:bg-[#1A2920] rounded cursor-pointer"
                        title="Marcar completado"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={async () => {
                        await deleteReminder(rem.id);
                        loadAll(query);
                      }}
                      className="p-1 text-[#64748B] hover:text-[#EF4444] rounded cursor-pointer"
                      title="Eliminar"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              ))}
              {reminders.length === 0 && (
                <p className="text-xs text-[#64748B] py-4 text-center">
                  No hay recordatorios registrados.
                </p>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
