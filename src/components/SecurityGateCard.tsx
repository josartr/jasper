import { AlertTriangle, CheckCircle2, ShieldAlert, XCircle } from 'lucide-react';
import type { PendingConfirmation } from '../types/jasper.ts';

interface SecurityGateCardProps {
  confirmation: PendingConfirmation;
  busy: boolean;
  onDecision: (token: string, approved: boolean) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export function SecurityGateCard({ confirmation, busy, onDecision }: SecurityGateCardProps) {
  const isPending = confirmation.status === 'pending';
  const isConfirmed = confirmation.status === 'confirmed';

  return (
    <div className="mt-4 rounded-lg border border-[#3B2A1A] bg-[#14110E] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#292018]">
        <div className="flex items-center gap-2 text-sm font-display font-semibold text-[#F59E0B]">
          <ShieldAlert className="w-4 h-4 shrink-0" />
          <span>Confirmación de seguridad requerida</span>
        </div>
        <div className="flex items-center gap-2 text-xs text-[#94A3B8] font-mono tabular-nums">
          <span>{confirmation.toolName}</span>
          <span aria-hidden="true">·</span>
          <span className={confirmation.riskLevel === 'alto' ? 'text-[#EF4444]' : 'text-[#F59E0B]'}>
            Riesgo {confirmation.riskLevel}
          </span>
        </div>
      </div>

      <div className="mt-3 space-y-3">
        <div>
          <p className="text-sm font-medium text-[#F8FAFC]">{confirmation.actionLabel}</p>
          <p className="mt-1 text-xs leading-relaxed text-[#CBD5E1]">{confirmation.riskSummary}</p>
        </div>

        {confirmation.affectedFiles.length > 0 && (
          <div className="overflow-x-auto rounded border border-[#26201A] bg-[#0D0C0A]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#26201A] text-[#94A3B8]">
                  <th className="py-2 px-3 font-medium">Archivo afectado</th>
                  <th className="py-2 px-3 font-medium">Estado</th>
                  <th className="py-2 px-3 font-medium text-right">Tamaño</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E1A16] font-mono tabular-nums">
                {confirmation.affectedFiles.map((file) => (
                  <tr key={file.path} className="text-[#E2E8F0]">
                    <td className="py-2 px-3">{file.path}</td>
                    <td className="py-2 px-3 font-sans">
                      {file.modifiedToday ? (
                        <span className="inline-flex items-center gap-1 text-[#F59E0B]">
                          <AlertTriangle className="w-3 h-3 shrink-0" />
                          Modificado hoy
                        </span>
                      ) : (
                        <span className="text-[#94A3B8]">Previo</span>
                      )}
                    </td>
                    <td className="py-2 px-3 text-right text-[#94A3B8]">
                      {formatBytes(file.sizeBytes)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="pt-1 flex flex-wrap items-center justify-between gap-3">
          {isPending ? (
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                disabled={busy}
                onClick={() => onDecision(confirmation.token, true)}
                className="px-4 py-2 rounded-md text-xs font-medium bg-[#DC2626] hover:bg-[#B91C1C] disabled:opacity-50 text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {busy ? 'Ejecutando...' : 'Confirmar ejecución'}
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => onDecision(confirmation.token, false)}
                className="px-4 py-2 rounded-md text-xs font-medium border border-[#334155] bg-[#161E29] hover:bg-[#1E293B] disabled:opacity-50 text-[#E2E8F0] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Cancelar
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-2 text-xs font-medium">
              {isConfirmed ? (
                <>
                  <CheckCircle2 className="w-4 h-4 text-[#16A34A]" />
                  <span className="text-[#16A34A]">Confirmado y ejecutado por Arturo</span>
                </>
              ) : (
                <>
                  <XCircle className="w-4 h-4 text-[#94A3B8]" />
                  <span className="text-[#94A3B8]">Cancelado — archivos conservados</span>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
