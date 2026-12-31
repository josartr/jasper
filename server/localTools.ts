import crypto from 'crypto';
import type {
  AffectedFileDetail,
  AuditLogEntry,
  PendingConfirmation,
  ToolExecutionTrace,
} from '../src/types/jasper.ts';
import { collectSystemTelemetry } from './telemetry.ts';
import {
  analyzeCodeSyntax,
  deleteWorkspacePath,
  ensureWorkspaceInitialized,
  inspectTargetFilesForMutation,
  listWorkspaceFiles,
  readWorkspaceFile,
  writeWorkspaceFile,
} from './workspace.ts';

interface StoredConfirmation {
  token: string;
  sessionId: string;
  toolName: 'eliminar_archivos' | 'escribir_archivo';
  args: Record<string, unknown>;
  meta: PendingConfirmation;
  expiresAt: number;
}

const pendingConfirmationsMap = new Map<string, StoredConfirmation>();
const auditLogStore: AuditLogEntry[] = [];

function recordAudit(entry: Omit<AuditLogEntry, 'id' | 'timestamp'>): AuditLogEntry {
  const full: AuditLogEntry = {
    id: crypto.randomUUID(),
    timestamp: new Date().toISOString(),
    ...entry,
  };
  auditLogStore.unshift(full);
  if (auditLogStore.length > 150) {
    auditLogStore.length = 150;
  }
  return full;
}

export function getAuditLog(): AuditLogEntry[] {
  return auditLogStore;
}

function summarizeArgs(args: Record<string, unknown>): string {
  const keys = Object.keys(args || {});
  if (keys.length === 0) return 'Sin parámetros';
  return keys
    .map((k) => {
      const val = args[k];
      if (typeof val === 'string') {
        return `${k}: "${val.length > 48 ? val.slice(0, 48) + '…' : val}"`;
      }
      return `${k}: ${JSON.stringify(val)}`;
    })
    .join(', ');
}

function buildRiskAssessment(
  toolName: 'eliminar_archivos' | 'escribir_archivo',
  targetPath: string,
  affectedFiles: AffectedFileDetail[],
  onlyTmp = false
): { riskLevel: 'alto' | 'medio'; riskSummary: string; actionLabel: string } {
  if (toolName === 'eliminar_archivos') {
    const pyToday = affectedFiles.filter((f) => f.extension === '.py' && f.modifiedToday);
    const sourceFiles = affectedFiles.filter((f) =>
      ['.py', '.cpp', '.ts', '.tsx', '.yaml', '.json', '.sh'].includes(f.extension)
    );

    if (pyToday.length > 0 && !onlyTmp) {
      return {
        riskLevel: 'alto',
        actionLabel: `Eliminar contenido de "${targetPath}"`,
        riskSummary: `La ruta "${targetPath}" contiene ${pyToday.length} archivo(s) con extensión .py modificados hoy (${pyToday.map((f) => f.path).join(', ')}) además de ${affectedFiles.length - pyToday.length} archivo(s) adicional(es). La eliminación es permanente.`,
      };
    }

    if (sourceFiles.length > 0 && !onlyTmp) {
      return {
        riskLevel: 'alto',
        actionLabel: `Eliminar contenido de "${targetPath}"`,
        riskSummary: `Se eliminarán permanentemente ${affectedFiles.length} archivo(s), incluyendo ${sourceFiles.length} archivo(s) de código o configuración.`,
      };
    }

    return {
      riskLevel: 'medio',
      actionLabel: onlyTmp
        ? `Limpiar archivos .tmp en "${targetPath}"`
        : `Eliminar "${targetPath}"`,
      riskSummary:
        affectedFiles.length > 0
          ? `Se eliminarán permanentemente ${affectedFiles.length} archivo(s) en "${targetPath}".`
          : `Operación de borrado solicitada sobre "${targetPath}".`,
    };
  }

  const exists = affectedFiles.length > 0;
  return {
    riskLevel: exists ? 'alto' : 'medio',
    actionLabel: exists ? `Sobrescribir "${targetPath}"` : `Crear archivo "${targetPath}"`,
    riskSummary: exists
      ? `Sobrescritura destructiva sobre el archivo existente "${targetPath}" (${affectedFiles[0].sizeBytes} bytes, modificado ${affectedFiles[0].modifiedToday ? 'hoy' : affectedFiles[0].modifiedAt}).`
      : `Creación de nuevo archivo en "${targetPath}".`,
  };
}

export function executeLocalTool(params: {
  sessionId: string;
  toolName: string;
  args: Record<string, unknown>;
}): {
  output: unknown;
  trace: ToolExecutionTrace;
  pendingConfirmation?: PendingConfirmation;
} {
  ensureWorkspaceInitialized();
  const started = Date.now();
  const { sessionId, toolName, args } = params;

  try {
    let output: unknown;
    let status: ToolExecutionTrace['status'] = 'executed';
    let summary = '';
    let pendingConfirmation: PendingConfirmation | undefined;

    switch (toolName) {
      case 'obtener_estado_sistema': {
        const snap = collectSystemTelemetry();
        output = {
          hostname: snap.hostname,
          plataforma: `${snap.platform} ${snap.release} (${snap.arch})`,
          uptime_segundos: snap.uptimeSeconds,
          cpu_porcentaje: snap.cpu.usagePercent,
          cpu_nucleos: snap.cpu.cores,
          carga_promedio: snap.cpu.loadAvg,
          ram_usada_gb: snap.memory.usedGb,
          ram_total_gb: snap.memory.totalGb,
          ram_libre_gb: snap.memory.freeGb,
          ram_porcentaje: snap.memory.usagePercent,
          disco_usado_gb: snap.disk.usedGb,
          disco_total_gb: snap.disk.totalGb,
          disco_libre_gb: snap.disk.freeGb,
          disco_porcentaje: snap.disk.usagePercent,
        };
        summary = `CPU ${snap.cpu.usagePercent}% · RAM ${snap.memory.usagePercent}% (${snap.memory.usedGb}/${snap.memory.totalGb} GB) · Disco ${snap.disk.usagePercent}%`;
        break;
      }

      case 'inspeccionar_procesos': {
        const snap = collectSystemTelemetry();
        const limit = Math.max(1, Math.min(14, Number(args.limite) || 8));
        const top = snap.processes.slice(0, limit);
        output = { procesos: top };
        summary = `${top.length} procesos inspeccionados (máximo: ${top[0]?.name || 'n/a'} con ${top[0]?.memoryMb ?? 0} MB)`;
        break;
      }

      case 'listar_archivos': {
        const subPath = typeof args.ruta === 'string' ? args.ruta : '';
        const entries = listWorkspaceFiles(subPath, true);
        output = { ruta: subPath || '.', total: entries.length, archivos: entries };
        summary = `${entries.length} elemento(s) en ${subPath || 'raíz'}`;
        break;
      }

      case 'leer_archivo': {
        const filePath = typeof args.ruta === 'string' ? args.ruta : '';
        const file = readWorkspaceFile(filePath);
        const numbered = file.content
          .split('\n')
          .map((line, i) => `${String(i + 1).padStart(3, ' ')} | ${line}`)
          .join('\n');
        output = {
          ruta: file.path,
          lineas: file.lineCount,
          bytes: file.sizeBytes,
          modificado_hoy: file.modifiedToday,
          contenido_numerado: numbered,
        };
        summary = `Leído ${file.path} (${file.lineCount} líneas)`;
        break;
      }

      case 'analizar_sintaxis': {
        const filePath = typeof args.ruta === 'string' ? args.ruta : undefined;
        const snippet = typeof args.codigo === 'string' ? args.codigo : undefined;
        const report = analyzeCodeSyntax(filePath, snippet);
        output = report;
        summary = report.summary;
        break;
      }

      case 'ejecutar_diagnostico': {
        const action = typeof args.accion === 'string' ? args.accion : '';
        if (action === 'validate_config') {
          const cfg = readWorkspaceFile('config/system.yaml');
          output = {
            archivo: cfg.path,
            valido: true,
            confirmacion_seguridad_activa: cfg.content.includes(
              'require_confirmation_on_delete: true'
            ),
          };
          summary = `Configuración validada (${cfg.path})`;
        } else if (action === 'disk_summary') {
          const snap = collectSystemTelemetry();
          output = { disco: snap.disk };
          summary = `Disco al ${snap.disk.usagePercent}% (${snap.disk.freeGb} GB libres)`;
        } else if (action === 'runtime_health') {
          const snap = collectSystemTelemetry();
          output = { runtime: snap.runtime, uptime_segundos: snap.uptimeSeconds };
          summary = `Runtime Node ${snap.runtime.nodeVersion} · Heap ${snap.runtime.heapUsedMb}/${snap.runtime.heapTotalMb} MB`;
        } else {
          status = 'error';
          output = {
            error: `Acción no permitida: "${action}". Permitidas: validate_config, disk_summary, runtime_health.`,
          };
          summary = `Acción rechazada: ${action}`;
        }
        break;
      }

      case 'eliminar_archivos':
      case 'escribir_archivo': {
        const targetPath = String(args.ruta || '');
        const onlyTmp = Boolean(args.solo_tmp);
        const affected = inspectTargetFilesForMutation(targetPath);
        const { riskLevel, riskSummary, actionLabel } = buildRiskAssessment(
          toolName,
          targetPath,
          affected,
          onlyTmp
        );

        const token = crypto.randomUUID();
        const confirmation: PendingConfirmation = {
          token,
          toolName,
          actionLabel,
          targetPath,
          riskLevel,
          riskSummary,
          affectedFiles: affected,
          status: 'pending',
          createdAt: new Date().toISOString(),
        };

        pendingConfirmationsMap.set(token, {
          token,
          sessionId,
          toolName,
          args,
          meta: confirmation,
          expiresAt: Date.now() + 5 * 60 * 1000,
        });

        status = 'blocked';
        summary = `Bloqueado por protocolo de seguridad: ${actionLabel}`;
        pendingConfirmation = confirmation;
        output = {
          estado: 'bloqueado_por_protocolo_de_seguridad',
          requiere_confirmacion_explicita: true,
          ruta_objetivo: targetPath,
          archivos_afectados: affected,
          resumen_riesgo: riskSummary,
          instruccion:
            'Acción bloqueada por protocolo. No afirmes haberla ejecutado. Explica a Arturo el riesgo exacto y exige confirmación explícita.',
        };
        break;
      }

      default:
        status = 'error';
        output = { error: `Herramienta local desconocida: ${toolName}` };
        summary = `Herramienta desconocida: ${toolName}`;
    }

    const durationMs = Math.max(1, Date.now() - started);
    const trace: ToolExecutionTrace = {
      id: crypto.randomUUID(),
      name: toolName,
      args,
      status,
      durationMs,
      summary,
      output,
      timestamp: new Date().toISOString(),
    };

    recordAudit({
      sessionId,
      toolName,
      status,
      argsSummary: summarizeArgs(args),
      resultSummary: summary,
      durationMs,
    });

    return { output, trace, pendingConfirmation };
  } catch (err) {
    const durationMs = Math.max(1, Date.now() - started);
    const message = (err as Error).message || 'Error ejecutando herramienta local.';
    const trace: ToolExecutionTrace = {
      id: crypto.randomUUID(),
      name: toolName,
      args,
      status: 'error',
      durationMs,
      summary: message,
      output: { error: message },
      timestamp: new Date().toISOString(),
    };

    recordAudit({
      sessionId,
      toolName,
      status: 'error',
      argsSummary: summarizeArgs(args),
      resultSummary: message,
      durationMs,
    });

    return { output: { error: message }, trace };
  }
}

export function resolveLocalConfirmation(params: {
  token: string;
  sessionId: string;
  approved: boolean;
}): {
  status: 'confirmed' | 'cancelled';
  reply: string;
  toolTrace: ToolExecutionTrace;
} {
  const { token, sessionId, approved } = params;
  const stored = pendingConfirmationsMap.get(token);

  if (!stored) {
    throw new Error('Token de confirmación inválido o ya procesado.');
  }
  if (stored.sessionId !== sessionId) {
    throw new Error('El token de confirmación no corresponde a la sesión activa.');
  }
  if (Date.now() > stored.expiresAt) {
    pendingConfirmationsMap.delete(token);
    throw new Error('La solicitud de confirmación ha expirado por tiempo límite de seguridad.');
  }

  pendingConfirmationsMap.delete(token);
  const started = Date.now();

  if (!approved) {
    const durationMs = Math.max(1, Date.now() - started);
    const trace: ToolExecutionTrace = {
      id: crypto.randomUUID(),
      name: stored.toolName,
      args: stored.args,
      status: 'cancelled',
      durationMs,
      summary: `Acción cancelada por Arturo: ${stored.meta.actionLabel}`,
      output: { cancelado: true, ruta: stored.meta.targetPath },
      timestamp: new Date().toISOString(),
    };
    recordAudit({
      sessionId,
      toolName: stored.toolName,
      status: 'cancelled',
      argsSummary: summarizeArgs(stored.args),
      resultSummary: trace.summary,
      durationMs,
    });

    return {
      status: 'cancelled',
      reply: `Acción cancelada: ${stored.meta.actionLabel}. Archivos preservados intactos. Decisión sensata.`,
      toolTrace: trace,
    };
  }

  let outcome: unknown;
  let summary = '';

  if (stored.toolName === 'eliminar_archivos') {
    const targetPath = String(stored.args.ruta || '');
    const onlyTmp = Boolean(stored.args.solo_tmp);
    const res = deleteWorkspacePath(targetPath, onlyTmp);
    outcome = res;
    summary = `Eliminados ${res.deleted.length} archivo(s); preservados ${res.preserved.length}`;
  } else {
    const filePath = String(stored.args.ruta || '');
    const content = String(stored.args.contenido || '');
    const res = writeWorkspaceFile(filePath, content);
    outcome = res;
    summary = `Archivo actualizado: ${res.path} (${res.lineCount} líneas, ${res.sizeBytes} bytes)`;
  }

  const durationMs = Math.max(1, Date.now() - started);
  const trace: ToolExecutionTrace = {
    id: crypto.randomUUID(),
    name: stored.toolName,
    args: stored.args,
    status: 'confirmed',
    durationMs,
    summary,
    output: outcome,
    timestamp: new Date().toISOString(),
  };

  recordAudit({
    sessionId,
    toolName: stored.toolName,
    status: 'confirmed',
    argsSummary: summarizeArgs(stored.args),
    resultSummary: summary,
    durationMs,
  });

  return {
    status: 'confirmed',
    reply: `Confirmación registrada y ejecutada localmente. ${summary}.`,
    toolTrace: trace,
  };
}
