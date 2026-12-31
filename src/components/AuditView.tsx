import { useState } from 'react';
import { RefreshCw, Search } from 'lucide-react';
import type { AuditLogEntry } from '../types/jasper.ts';

interface AuditViewProps {
  entries: AuditLogEntry[];
  loading: boolean;
  onRefresh: () => void;
}

type StatusFilter = 'all' | 'executed' | 'blocked' | 'confirmed' | 'cancelled';

const STATUS_META: Record<AuditLogEntry['status'], { label: string; color: string }> = {
  executed: { label: 'Ejecutado', color: 'text-[#16A34A]' },
  blocked: { label: 'Bloqueado', color: 'text-[#F59E0B]' },
  confirmed: { label: 'Confirmado', color: 'text-[#16A34A]' },
  cancelled: { label: 'Cancelado', color: 'text-[#94A3B8]' },
  error: { label: 'Error', color: 'text-[#EF4444]' },
};

const FILTER_OPTIONS: Array<{ value: StatusFilter; label: string }> = [
  { value: 'all', label: 'Todos' },
  { value: 'executed', label: 'Ejecutados' },
  { value: 'blocked', label: 'Bloqueados' },
  { value: 'confirmed', label: 'Confirmados' },
  { value: 'cancelled', label: 'Cancelados' },
];

export function AuditView({ entries, loading, onRefresh }: AuditViewProps) {
  const [filter, setFilter] = useState<StatusFilter>('all');
  const [query, setQuery] = useState('');

  const filtered = entries.filter((entry) => {
    if (filter !== 'all' && entry.status !== filter) return false;
    if (query.trim()) {
      const q = query.toLowerCase();
      return (
        entry.toolName.toLowerCase().includes(q) ||
        entry.argsSummary.toLowerCase().includes(q) ||
        entry.resultSummary.toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="max-w-6xl mx-auto space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#1E293B]">
          <div>
            <h1 className="font-display text-xl font-semibold text-[#F8FAFC]">
              Registro de ejecución y seguridad
            </h1>
            <p className="mt-1 text-xs text-[#8B98A5]">
              Historial real de herramientas locales invocadas, bloqueos preventivos y decisiones de Arturo.
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md border border-[#1E293B] bg-[#111720] hover:bg-[#17202D] text-xs font-medium text-[#E2E8F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Actualizar</span>
          </button>
        </div>

        {/* Filter bar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 rounded-lg bg-[#111720] border border-[#1E293B]">
            {FILTER_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setFilter(opt.value)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  filter === opt.value
                    ? 'bg-[#1D2838] text-[#F8FAFC]'
                    : 'text-[#8B98A5] hover:text-[#E2E8F0]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="relative w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filtrar herramienta o resultado..."
              className="w-full pl-8 pr-3 py-2 rounded-md border border-[#1E293B] bg-[#111720] text-xs text-[#F1F5F9] placeholder:text-[#64748B] focus:outline-none focus:border-[#38BDF8]"
            />
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-10 text-center space-y-2">
            <p className="font-display text-sm font-semibold text-[#E2E8F0]">
              Sin registros coincidentes
            </p>
            <p className="text-xs text-[#8B98A5]">
              Cada herramienta ejecutada o bloqueada por J.A.S.P.E.R. aparecerá aquí con su marca temporal exacta.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto rounded-lg border border-[#1E293B] bg-[#111720]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E293B] text-[#8B98A5]">
                  <th className="py-2.5 px-4 font-medium">Hora</th>
                  <th className="py-2.5 px-4 font-medium">Herramienta</th>
                  <th className="py-2.5 px-4 font-medium">Estado</th>
                  <th className="py-2.5 px-4 font-medium">Resumen</th>
                  <th className="py-2.5 px-4 font-medium text-right">Latencia</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1A2230]">
                {filtered.map((entry) => {
                  const meta = STATUS_META[entry.status];
                  return (
                    <tr key={entry.id} className="hover:bg-[#151D28] transition-colors">
                      <td className="py-2.5 px-4 font-mono tabular-nums text-[#8B98A5] whitespace-nowrap">
                        {new Date(entry.timestamp).toLocaleTimeString('es-ES')}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-[#F1F5F9] whitespace-nowrap">
                        {entry.toolName}
                      </td>
                      <td className={`py-2.5 px-4 font-medium whitespace-nowrap ${meta.color}`}>
                        {meta.label}
                      </td>
                      <td className="py-2.5 px-4 text-[#CBD5E1] max-w-md truncate">
                        {entry.resultSummary}
                      </td>
                      <td className="py-2.5 px-4 font-mono tabular-nums text-right text-[#94A3B8] whitespace-nowrap">
                        {entry.durationMs} ms
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
