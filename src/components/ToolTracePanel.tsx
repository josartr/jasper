import { useState } from 'react';
import { ChevronDown, ChevronRight, Wrench } from 'lucide-react';
import type { ToolExecutionTrace } from '../types/jasper.ts';

interface ToolTracePanelProps {
  traces: ToolExecutionTrace[];
}

const STATUS_LABELS: Record<ToolExecutionTrace['status'], { text: string; color: string }> = {
  executed: { text: 'Ejecutado', color: 'text-[#16A34A]' },
  blocked: { text: 'Bloqueado por protocolo', color: 'text-[#F59E0B]' },
  confirmed: { text: 'Confirmado', color: 'text-[#16A34A]' },
  cancelled: { text: 'Cancelado', color: 'text-[#94A3B8]' },
  error: { text: 'Error', color: 'text-[#EF4444]' },
};

export function ToolTracePanel({ traces }: ToolTracePanelProps) {
  const [expanded, setExpanded] = useState(false);

  if (!traces || traces.length === 0) return null;

  return (
    <div className="mb-3 rounded-lg border border-[#1E293B] bg-[#0E131B]">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-center justify-between gap-3 px-3.5 py-2.5 text-left text-xs text-[#94A3B8] hover:text-[#E2E8F0] transition-colors cursor-pointer"
      >
        <div className="flex items-center gap-2 min-w-0">
          <Wrench className="w-3.5 h-3.5 text-[#38BDF8] shrink-0" />
          <span className="font-medium text-[#CBD5E1] whitespace-nowrap shrink-0">
            Herramientas locales ({traces.length})
          </span>
          <span aria-hidden="true" className="text-[#475569]">·</span>
          <span className="truncate font-mono text-[#8B98A5]">
            {traces.map((t) => t.name).join(', ')}
          </span>
        </div>
        <div className="flex items-center gap-2 shrink-0 font-mono tabular-nums">
          <span>
            {traces.reduce((acc, t) => acc + t.durationMs, 0)} ms
          </span>
          {expanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
        </div>
      </button>

      {expanded && (
        <div className="border-t border-[#1E293B] divide-y divide-[#1A2230]">
          {traces.map((trace) => {
            const st = STATUS_LABELS[trace.status];
            return (
              <div key={trace.id} className="px-3.5 py-3 text-xs space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-mono">
                    <span className="text-[#E2E8F0] font-medium">{trace.name}</span>
                    <span aria-hidden="true" className="text-[#475569]">·</span>
                    <span className={`font-sans font-medium ${st.color}`}>{st.text}</span>
                  </div>
                  <span className="font-mono tabular-nums text-[#64748B]">{trace.durationMs} ms</span>
                </div>
                <p className="text-[#94A3B8]">{trace.summary}</p>
                {trace.output !== undefined && (
                  <pre className="p-2.5 rounded bg-[#090D12] border border-[#1E293B] overflow-x-auto max-h-48 font-mono text-[11.5px] leading-relaxed text-[#94A3B8]">
                    {JSON.stringify(trace.output, null, 2)}
                  </pre>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
