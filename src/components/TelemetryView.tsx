import { RefreshCw } from 'lucide-react';
import type { TelemetrySnapshot } from '../types/jasper.ts';

interface TelemetryViewProps {
  telemetry: TelemetrySnapshot | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onRequestAnalysis: () => void;
}

function formatUptime(seconds: number): string {
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  if (days > 0) return `${days}d ${hours}h ${mins}m`;
  if (hours > 0) return `${hours}h ${mins}m`;
  return `${mins}m ${seconds % 60}s`;
}

function statusDescriptor(pct: number, warn: number, crit: number): {
  label: string;
  textColor: string;
  barColor: string;
} {
  if (pct >= crit) {
    return { label: 'Crítico', textColor: 'text-[#EF4444]', barColor: 'bg-[#DC2626]' };
  }
  if (pct >= warn) {
    return { label: 'Elevado', textColor: 'text-[#F59E0B]', barColor: 'bg-[#D97706]' };
  }
  return { label: 'Nominal', textColor: 'text-[#16A34A]', barColor: 'bg-[#16A34A]' };
}

export function TelemetryView({
  telemetry,
  loading,
  error,
  onRefresh,
  onRequestAnalysis,
}: TelemetryViewProps) {
  if (error && !telemetry) {
    return (
      <div className="p-8 max-w-5xl mx-auto">
        <div className="rounded-lg border border-[#451A1A] bg-[#170E0E] p-5 text-sm text-[#FCA5A5]">
          Error al recolectar telemetría local: {error}
        </div>
      </div>
    );
  }

  if (!telemetry) {
    return (
      <div className="p-8 max-w-6xl mx-auto space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="h-28 rounded-lg border border-[#1E293B] bg-[#111720] animate-pulse" />
          ))}
        </div>
        <div className="h-64 rounded-lg border border-[#1E293B] bg-[#111720] animate-pulse" />
      </div>
    );
  }

  const cpuState = statusDescriptor(telemetry.cpu.usagePercent, 75, 90);
  const memState = statusDescriptor(telemetry.memory.usagePercent, 80, 92);
  const diskState = statusDescriptor(telemetry.disk.usagePercent, 85, 95);

  return (
    <div className="h-full overflow-y-auto px-6 py-6">
      <div className="max-w-6xl mx-auto space-y-8">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#1E293B]">
          <div>
            <h1 className="font-display text-xl font-semibold text-[#F8FAFC]">
              Telemetría del nodo local
            </h1>
            <p className="mt-1 text-xs text-[#8B98A5] font-mono tabular-nums">
              {telemetry.hostname} · {telemetry.platform} {telemetry.release} ({telemetry.arch}) · Uptime {formatUptime(telemetry.uptimeSeconds)}
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md border border-[#1E293B] bg-[#111720] hover:bg-[#17202D] text-xs font-medium text-[#E2E8F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Actualizar</span>
            </button>
            <button
              type="button"
              onClick={onRequestAnalysis}
              className="px-4 py-2 rounded-md bg-[#0284C7] hover:bg-[#0369A1] text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Solicitar diagnóstico
            </button>
          </div>
        </div>

        {/* Primary 4-column KPI strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#94A3B8]">Uso de CPU</span>
              <span className={`font-medium ${cpuState.textColor}`}>{cpuState.label}</span>
            </div>
            <div className="font-mono tabular-nums text-2xl font-semibold text-[#F8FAFC]">
              {telemetry.cpu.usagePercent.toFixed(1)}%
            </div>
            <div className="h-1.5 w-full rounded bg-[#1E293B] overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${cpuState.barColor}`}
                style={{ width: `${Math.min(100, telemetry.cpu.usagePercent)}%` }}
              />
            </div>
            <p className="text-[11px] font-mono tabular-nums text-[#64748B]">
              {telemetry.cpu.cores} núcleos · Carga {telemetry.cpu.loadAvg.join(' / ')}
            </p>
          </div>

          <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#94A3B8]">Memoria RAM</span>
              <span className={`font-medium ${memState.textColor}`}>{memState.label}</span>
            </div>
            <div className="font-mono tabular-nums text-2xl font-semibold text-[#F8FAFC]">
              {telemetry.memory.usagePercent.toFixed(1)}%
            </div>
            <div className="h-1.5 w-full rounded bg-[#1E293B] overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${memState.barColor}`}
                style={{ width: `${Math.min(100, telemetry.memory.usagePercent)}%` }}
              />
            </div>
            <p className="text-[11px] font-mono tabular-nums text-[#64748B]">
              {telemetry.memory.usedGb.toFixed(2)} GB usados de {telemetry.memory.totalGb.toFixed(2)} GB
            </p>
          </div>

          <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#94A3B8]">Almacenamiento</span>
              <span className={`font-medium ${diskState.textColor}`}>{diskState.label}</span>
            </div>
            <div className="font-mono tabular-nums text-2xl font-semibold text-[#F8FAFC]">
              {telemetry.disk.usagePercent.toFixed(1)}%
            </div>
            <div className="h-1.5 w-full rounded bg-[#1E293B] overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${diskState.barColor}`}
                style={{ width: `${Math.min(100, telemetry.disk.usagePercent)}%` }}
              />
            </div>
            <p className="text-[11px] font-mono tabular-nums text-[#64748B]">
              {telemetry.disk.freeGb.toFixed(1)} GB libres de {telemetry.disk.totalGb.toFixed(1)} GB
            </p>
          </div>

          <div className="rounded-lg border border-[#1E293B] bg-[#111720] p-4 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[#94A3B8]">Runtime local</span>
              <span className="font-medium text-[#38BDF8]">{telemetry.runtime.nodeVersion}</span>
            </div>
            <div className="font-mono tabular-nums text-2xl font-semibold text-[#F8FAFC]">
              {telemetry.runtime.rssMb.toFixed(1)} MB
            </div>
            <div className="h-1.5 w-full rounded bg-[#1E293B] overflow-hidden">
              <div
                className="h-full bg-[#38BDF8]"
                style={{
                  width: `${Math.min(
                    100,
                    telemetry.runtime.heapTotalMb > 0
                      ? (telemetry.runtime.heapUsedMb / telemetry.runtime.heapTotalMb) * 100
                      : 0
                  )}%`,
                }}
              />
            </div>
            <p className="text-[11px] font-mono tabular-nums text-[#64748B]">
              PID {telemetry.runtime.pid} · Heap {telemetry.runtime.heapUsedMb.toFixed(1)}/{telemetry.runtime.heapTotalMb.toFixed(1)} MB
            </p>
          </div>
        </div>

        {/* Per-Core CPU Breakdown */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold text-[#F1F5F9]">
              Distribución por núcleo
            </h2>
            <span className="text-xs font-mono text-[#64748B] truncate max-w-md">
              {telemetry.cpu.model}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
            {telemetry.cpu.perCore.map((core) => {
              const st = statusDescriptor(core.usagePercent, 75, 90);
              return (
                <div
                  key={core.core}
                  className="rounded-md border border-[#1E293B] bg-[#111720] p-3 space-y-2"
                >
                  <div className="flex items-center justify-between text-xs font-mono tabular-nums">
                    <span className="text-[#94A3B8]">CPU {core.core}</span>
                    <span className="text-[#E2E8F0] font-medium">{core.usagePercent.toFixed(0)}%</span>
                  </div>
                  <div className="h-1 w-full rounded bg-[#1E293B] overflow-hidden">
                    <div
                      className={`h-full ${st.barColor}`}
                      style={{ width: `${Math.min(100, core.usagePercent)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Active Processes Table */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold text-[#F1F5F9]">
              Procesos principales por memoria residente
            </h2>
            <span className="text-xs font-mono tabular-nums text-[#64748B]">
              Muestra: {new Date(telemetry.timestamp).toLocaleTimeString('es-ES')}
            </span>
          </div>
          <div className="overflow-x-auto rounded-lg border border-[#1E293B] bg-[#111720]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E293B] text-[#8B98A5]">
                  <th className="py-2.5 px-4 font-medium">PID</th>
                  <th className="py-2.5 px-4 font-medium">Proceso</th>
                  <th className="py-2.5 px-4 font-medium">Estado</th>
                  <th className="py-2.5 px-4 font-medium text-right">CPU aprox.</th>
                  <th className="py-2.5 px-4 font-medium text-right">Memoria RSS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1A2230] font-mono tabular-nums">
                {telemetry.processes.map((proc) => (
                  <tr key={proc.pid} className="hover:bg-[#151D28] transition-colors">
                    <td className="py-2.5 px-4 text-[#94A3B8]">{proc.pid}</td>
                    <td className="py-2.5 px-4 text-[#F1F5F9] font-medium">{proc.name}</td>
                    <td className="py-2.5 px-4 font-sans text-[#CBD5E1]">{proc.state}</td>
                    <td className="py-2.5 px-4 text-right text-[#CBD5E1]">
                      {proc.cpuPercent.toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 text-right text-[#F1F5F9]">
                      {proc.memoryMb.toFixed(1)} MB
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
