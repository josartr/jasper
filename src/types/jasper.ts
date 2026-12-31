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

export interface TurnMetrics {
  model?: string;
  ttft_ms?: number;
  total_ms?: number;
  prompt_tokens?: number;
  eval_tokens?: number;
  tokens_per_sec?: number;
  tool_calls_count?: number;
  rounds?: number;
  had_image?: boolean;
  voice_mode?: boolean;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  thinking?: string;
  timestamp: string;
  voiceInput?: boolean;
  image?: {
    dataUrl: string;
    name: string;
    mimeType: string;
  };
  toolTraces?: ToolExecutionTrace[];
  pendingConfirmation?: PendingConfirmation;
  metrics?: TurnMetrics;
  error?: boolean;
}

export interface JasperSession {
  id: string;
  title: string;
  summary?: string;
  createdAt: string;
  updatedAt: string;
  messageCount?: number;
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
  riskLevel?: string;
  status: 'executed' | 'blocked' | 'confirmed' | 'cancelled' | 'error';
  argsSummary: string;
  resultSummary: string;
  durationMs: number;
}

export interface MemoryFact {
  id: string;
  category: string;
  key: string;
  content: string;
  confidence: number;
  source: string;
  score?: number;
  created_at: string;
  updated_at: string;
}

export interface ReminderItem {
  id: string;
  title: string;
  details: string;
  due_at: string;
  status: 'pending' | 'completed';
  notified: number;
  created_at: string;
  completed_at?: string | null;
}

export interface ProactiveAlert {
  id: string;
  source: string;
  severity: 'info' | 'warning' | 'critical';
  message: string;
  metric_key: string;
  payload: Record<string, unknown>;
  acknowledged: boolean;
  created_at: string;
}

export interface TrainingLogEntry {
  id: string;
  timestamp: string;
  session_id: string;
  model: string;
  approved: boolean;
  rejected: boolean;
  corrected_response: string | null;
  has_image: boolean;
  voice_mode: boolean;
  messages: Array<{
    role: string;
    content: string;
    tool_calls?: unknown[];
    tool_name?: string;
  }>;
}

export interface TrainingStats {
  seedCount: number;
  dpoSeedCount: number;
  rawCount: number;
  rawApproved: number;
  rawRejected: number;
  trainCompiledCount: number;
  valCompiledCount: number;
  evalCasesCount: number;
  loggingEnabled: boolean;
}

export interface AgentStreamEvent {
  type:
    | 'status'
    | 'thinking'
    | 'token'
    | 'tool_start'
    | 'tool_result'
    | 'confirmation_required'
    | 'confirmation_resolved'
    | 'proactive_alert'
    | 'reminder_due'
    | 'done'
    | 'error';
  session_id: string;
  payload: Record<string, unknown>;
  timestamp: string;
}

export interface LLMModelTag {
  name: string;
  sizeGb: number;
  ownedBy?: string;
}

export interface BackendHealth {
  status: string;
  version: string;
  model: string;
  llmOnline: boolean;
  llmUrl: string;
  runtimeManaged?: boolean;
  runtimeError?: string;
  models: LLMModelTag[];
  proactiveEnabled: boolean;
  toolsCount: number;
  toolSelectionMode?: string;
  thinkByDefault?: boolean;
  authRequired: boolean;
}
