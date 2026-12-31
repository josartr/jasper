export interface AttachedImage {
  dataUrl: string;
  base64: string;
  mimeType: string;
  name: string;
  sizeBytes?: number;
}

export interface ToolExecutionTrace {
  id: string;
  name: string;
  args: Record<string, unknown>;
  status: 'executed' | 'blocked' | 'confirmed' | 'cancelled' | 'error';
  durationMs: number;
  summary: string;
  output?: unknown;
  timestamp: string;
}

export interface AffectedFileDetail {
  path: string;
  extension: string;
  sizeBytes: number;
  modifiedToday: boolean;
  modifiedAt: string;
}

export interface PendingConfirmation {
  token: string;
  toolName: string;
  actionLabel: string;
  targetPath: string;
  riskLevel: 'alto' | 'medio';
  riskSummary: string;
  affectedFiles: AffectedFileDetail[];
  status: 'pending' | 'confirmed' | 'cancelled';
  createdAt: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  voiceInput?: boolean;
  image?: {
    dataUrl: string;
    name: string;
    mimeType: string;
  };
  toolTraces?: ToolExecutionTrace[];
  pendingConfirmation?: PendingConfirmation;
  error?: boolean;
}

export interface JasperSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface CpuCoreMetric {
  core: number;
  model: string;
  speedMhz: number;
  usagePercent: number;
}

export interface ProcessMetric {
  pid: number;
  name: string;
  cpuPercent: number;
  memoryMb: number;
  state: string;
}

export interface TelemetrySnapshot {
  timestamp: string;
  hostname: string;
  platform: string;
  release: string;
  arch: string;
  uptimeSeconds: number;
  cpu: {
    model: string;
    cores: number;
    usagePercent: number;
    loadAvg: [number, number, number];
    perCore: CpuCoreMetric[];
  };
  memory: {
    totalGb: number;
    usedGb: number;
    freeGb: number;
    usagePercent: number;
  };
  disk: {
    totalGb: number;
    usedGb: number;
    freeGb: number;
    usagePercent: number;
    mount: string;
  };
  runtime: {
    nodeVersion: string;
    pid: number;
    rssMb: number;
    heapUsedMb: number;
    heapTotalMb: number;
  };
  processes: ProcessMetric[];
}

export interface WorkspaceFileEntry {
  path: string;
  name: string;
  type: 'file' | 'directory';
  sizeBytes: number;
  extension: string;
  modifiedAt: string;
  modifiedToday: boolean;
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  sessionId: string;
  toolName: string;
  status: 'executed' | 'blocked' | 'confirmed' | 'cancelled' | 'error';
  argsSummary: string;
  resultSummary: string;
  durationMs: number;
}
