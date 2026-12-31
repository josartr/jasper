import fs from 'fs';
import path from 'path';
import type { AffectedFileDetail, WorkspaceFileEntry } from '../src/types/jasper.ts';

export const WORKSPACE_ROOT = path.resolve(process.cwd(), 'jasper-workspace');

const SEED_FILES: Record<string, string> = {
  'README.md': `# Espacio de trabajo operativo — Arturo

Proyecto local de automatización y telemetría de sensores.

## Estructura
- \`src/pipeline.cpp\`: Núcleo de ingesta de telemetría (presenta error de compilación pendiente).
- \`scripts/monitor.py\`: Recolector de métricas en segundo plano.
- \`config/system.yaml\`: Parámetros de umbral de CPU, memoria y reintentos.
- \`logs/build.log\`: Último registro de compilación fallida.
- \`temp/\`: Carpeta temporal con archivos de caché y scripts de prueba modificados hoy.
`,
  'src/pipeline.cpp': `#include <iostream>
#include <vector>
#include <string>

struct TelemetryFrame {
  std::string sensorId;
  double value;
  long timestampMs;
};

class IngestionPipeline {
public:
  explicit IngestionPipeline(size_t maxBuffer) : maxBuffer_(maxBuffer) {}

  bool pushFrame(const TelemetryFrame& frame) {
    if (buffer_.size() >= maxBuffer_) {
      return false;
    }
    buffer_.push_back(frame);
    return true;
  }

  double computeAverage() const {
    if (buffer_.empty()) {
      return 0.0;
    }
    double total = 0.0;
    for (const auto& item : buffer_) {
      total += item.value;
    }
    return total / static_cast<double>(buffer_.size());
  }

  size_t count() const {
    return buffer_.size();
  }

private:
  size_t maxBuffer_;
  std::vector<TelemetryFrame> buffer_;
}

int main() {
  IngestionPipeline pipeline(128);
  pipeline.pushFrame({"thermal_01", 44.8, 1735584000000});
  pipeline.pushFrame({"thermal_01", 45.2, 1735584001000});
  std::cout << "Promedio térmico: " << pipeline.computeAverage() << std::endl;
  return 0;
}
`,
  'scripts/monitor.py': `"""Monitor de recursos locales y detección de anomalías."""
import json
import time
from dataclasses import dataclass


@dataclass
class Thresholds:
    cpu_warn_pct: float = 80.0
    ram_warn_pct: float = 85.0
    disk_warn_pct: float = 90.0


def evaluate_snapshot(cpu_pct: float, ram_pct: float, disk_pct: float) -> dict:
    limits = Thresholds()
    alerts = []
    if cpu_pct >= limits.cpu_warn_pct:
        alerts.append(f"CPU por encima del umbral ({cpu_pct:.1f}%)")
    if ram_pct >= limits.ram_warn_pct:
        alerts.append(f"RAM por encima del umbral ({ram_pct:.1f}%)")
    if disk_pct >= limits.disk_warn_pct:
        alerts.append(f"Disco por encima del umbral ({disk_pct:.1f}%)")
    return {
        "timestamp": int(time.time()),
        "nominal": len(alerts) == 0,
        "alerts": alerts,
    }


if __name__ == "__main__":
    sample = evaluate_snapshot(14.2, 68.1, 42.0)
    print(json.dumps(sample, indent=2, ensure_ascii=False))
`,
  'config/system.yaml': `service:
  name: jasper-local-node
  environment: local-engineering
  polling_interval_ms: 5000

thresholds:
  cpu_warning_percent: 80
  memory_warning_percent: 85
  disk_warning_percent: 90

security:
  require_confirmation_on_delete: true
  protect_source_extensions:
    - .py
    - .cpp
    - .ts
    - .yaml
`,
  'logs/build.log': `[14:12:08] g++ -std=c++20 -Wall -Wextra src/pipeline.cpp -o build/pipeline
src/pipeline.cpp:43:1: error: expected ';' after class definition
   41 |   std::vector<TelemetryFrame> buffer_;
   42 | }
      |  ^
      |  ;
   43 | int main() {
      | ~~~
1 error generated.
[14:12:08] Exit code: 1
`,
  'temp/cache_dump.tmp': `cached_frames=1024\nchecksum=a8f93c11\nstatus=stale\n`,
  'temp/calibration_draft.py': `# Borrador de calibración modificado hoy
def calibrate_offset(raw: float, drift: float = 0.015) -> float:
    return round(raw - drift, 4)
`,
  'temp/parse_sensors.py': `# Script temporal de parseo de tramas seriales
def parse_frame(line: str) -> tuple[str, float]:
    sensor, value = line.strip().split(",")
    return sensor, float(value)
`,
  'temp/quick_bench.py': `# Benchmark rápido de latencia de disco
import time

start = time.perf_counter()
_ = sum(i * i for i in range(10000))
elapsed_ms = (time.perf_counter() - start) * 1000
print(f"Elapsed: {elapsed_ms:.2f} ms")
`,
};

export function ensureWorkspaceInitialized(): void {
  if (!fs.existsSync(WORKSPACE_ROOT)) {
    fs.mkdirSync(WORKSPACE_ROOT, { recursive: true });
    for (const [relPath, content] of Object.entries(SEED_FILES)) {
      const fullPath = resolveSafeWorkspacePath(relPath);
      fs.mkdirSync(path.dirname(fullPath), { recursive: true });
      fs.writeFileSync(fullPath, content, 'utf8');
    }
  }
}

export function resolveSafeWorkspacePath(relPath = ''): string {
  const cleaned = (relPath || '').replace(/^\/+/, '').trim();
  const resolved = path.resolve(WORKSPACE_ROOT, cleaned);
  if (resolved !== WORKSPACE_ROOT && !resolved.startsWith(WORKSPACE_ROOT + path.sep)) {
    throw new Error(`Acceso denegado fuera del espacio de trabajo confinado: ${relPath}`);
  }
  if (fs.existsSync(resolved)) {
    const realRoot = fs.realpathSync(WORKSPACE_ROOT);
    const realTarget = fs.realpathSync(resolved);
    if (realTarget !== realRoot && !realTarget.startsWith(realRoot + path.sep)) {
      throw new Error(`Enlace simbólico fuera del espacio de trabajo confinado: ${relPath}`);
    }
  }
  return resolved;
}

function isSameUtcOrLocalDay(mtime: Date): boolean {
  const now = new Date();
  return (
    mtime.getFullYear() === now.getFullYear() &&
    mtime.getMonth() === now.getMonth() &&
    mtime.getDate() === now.getDate()
  );
}

export function listWorkspaceFiles(subPath = '', recursive = true): WorkspaceFileEntry[] {
  ensureWorkspaceInitialized();
  const base = resolveSafeWorkspacePath(subPath);
  if (!fs.existsSync(base)) {
    throw new Error(`Ruta no encontrada en el espacio de trabajo: ${subPath}`);
  }

  const stat = fs.statSync(base);
  if (!stat.isDirectory()) {
    const rel = path.relative(WORKSPACE_ROOT, base);
    return [
      {
        path: rel,
        name: path.basename(base),
        type: 'file',
        sizeBytes: stat.size,
        extension: path.extname(base).toLowerCase(),
        modifiedAt: stat.mtime.toISOString(),
        modifiedToday: isSameUtcOrLocalDay(stat.mtime),
      },
    ];
  }

  const entries: WorkspaceFileEntry[] = [];

  function walk(dir: string): void {
    const items = fs.readdirSync(dir, { withFileTypes: true });
    for (const item of items) {
      const full = path.join(dir, item.name);
      const rel = path.relative(WORKSPACE_ROOT, full);
      const itemStat = fs.statSync(full);
      if (item.isDirectory()) {
        entries.push({
          path: rel,
          name: item.name,
          type: 'directory',
          sizeBytes: 0,
          extension: '',
          modifiedAt: itemStat.mtime.toISOString(),
          modifiedToday: isSameUtcOrLocalDay(itemStat.mtime),
        });
        if (recursive) {
          walk(full);
        }
      } else {
        entries.push({
          path: rel,
          name: item.name,
          type: 'file',
          sizeBytes: itemStat.size,
          extension: path.extname(item.name).toLowerCase(),
          modifiedAt: itemStat.mtime.toISOString(),
          modifiedToday: isSameUtcOrLocalDay(itemStat.mtime),
        });
      }
    }
  }

  walk(base);
  return entries.sort((a, b) => {
    if (a.type !== b.type) return a.type === 'directory' ? -1 : 1;
    return a.path.localeCompare(b.path);
  });
}

export function readWorkspaceFile(relPath: string): {
  path: string;
  content: string;
  lineCount: number;
  sizeBytes: number;
  modifiedAt: string;
  modifiedToday: boolean;
} {
  ensureWorkspaceInitialized();
  const full = resolveSafeWorkspacePath(relPath);
  if (!fs.existsSync(full)) {
    throw new Error(`Archivo no encontrado: ${relPath}`);
  }
  const stat = fs.statSync(full);
  if (stat.isDirectory()) {
    throw new Error(`La ruta especificada es un directorio, no un archivo: ${relPath}`);
  }
  if (stat.size > 512 * 1024) {
    throw new Error(`El archivo excede el límite de lectura segura (512 KB): ${relPath}`);
  }
  const content = fs.readFileSync(full, 'utf8');
  return {
    path: path.relative(WORKSPACE_ROOT, full),
    content,
    lineCount: content.split('\n').length,
    sizeBytes: stat.size,
    modifiedAt: stat.mtime.toISOString(),
    modifiedToday: isSameUtcOrLocalDay(stat.mtime),
  };
}

export function inspectTargetFilesForMutation(relPath: string): AffectedFileDetail[] {
  ensureWorkspaceInitialized();
  const full = resolveSafeWorkspacePath(relPath);
  if (!fs.existsSync(full)) {
    return [];
  }
  const stat = fs.statSync(full);
  if (!stat.isDirectory()) {
    return [
      {
        path: path.relative(WORKSPACE_ROOT, full),
        extension: path.extname(full).toLowerCase(),
        sizeBytes: stat.size,
        modifiedToday: isSameUtcOrLocalDay(stat.mtime),
        modifiedAt: stat.mtime.toISOString(),
      },
    ];
  }

  const all = listWorkspaceFiles(relPath, true).filter((entry) => entry.type === 'file');
  return all.map((entry) => ({
    path: entry.path,
    extension: entry.extension,
    sizeBytes: entry.sizeBytes,
    modifiedToday: entry.modifiedToday,
    modifiedAt: entry.modifiedAt,
  }));
}

export function writeWorkspaceFile(relPath: string, content: string): {
  path: string;
  sizeBytes: number;
  lineCount: number;
  modifiedAt: string;
} {
  ensureWorkspaceInitialized();
  if (!relPath.trim()) {
    throw new Error('Ruta de archivo inválida.');
  }
  const full = resolveSafeWorkspacePath(relPath);
  if (full === WORKSPACE_ROOT) {
    throw new Error('No se puede sobrescribir la raíz del espacio de trabajo.');
  }
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, content, 'utf8');
  const stat = fs.statSync(full);
  return {
    path: path.relative(WORKSPACE_ROOT, full),
    sizeBytes: stat.size,
    lineCount: content.split('\n').length,
    modifiedAt: stat.mtime.toISOString(),
  };
}

export function deleteWorkspacePath(relPath: string, onlyTmpExtension = false): {
  deleted: string[];
  preserved: string[];
} {
  ensureWorkspaceInitialized();
  const full = resolveSafeWorkspacePath(relPath);
  if (full === WORKSPACE_ROOT) {
    throw new Error('Operación bloqueada: no se puede eliminar la raíz del espacio de trabajo.');
  }
  if (!fs.existsSync(full)) {
    throw new Error(`Ruta no encontrada: ${relPath}`);
  }

  const stat = fs.statSync(full);
  const deleted: string[] = [];
  const preserved: string[] = [];

  if (!stat.isDirectory()) {
    const ext = path.extname(full).toLowerCase();
    if (onlyTmpExtension && ext !== '.tmp') {
      preserved.push(path.relative(WORKSPACE_ROOT, full));
    } else {
      fs.unlinkSync(full);
      deleted.push(path.relative(WORKSPACE_ROOT, full));
    }
    return { deleted, preserved };
  }

  const files = listWorkspaceFiles(relPath, true).filter((entry) => entry.type === 'file');
  for (const file of files) {
    const fileFull = resolveSafeWorkspacePath(file.path);
    if (onlyTmpExtension && file.extension !== '.tmp') {
      preserved.push(file.path);
      continue;
    }
    fs.unlinkSync(fileFull);
    deleted.push(file.path);
  }

  return { deleted, preserved };
}

export function analyzeCodeSyntax(relPath?: string, codeSnippet?: string): {
  source: string;
  lineCount: number;
  issues: Array<{ line: number; severity: 'error' | 'warning'; message: string }>;
  summary: string;
} {
  let content = codeSnippet ?? '';
  let source = 'snippet';

  if (relPath) {
    const file = readWorkspaceFile(relPath);
    content = file.content;
    source = file.path;
  }

  const lines = content.split('\n');
  const issues: Array<{ line: number; severity: 'error' | 'warning'; message: string }> = [];

  // Check balanced braces/brackets/parens and C++/JS/TS class closing semicolons
  const stack: Array<{ char: string; line: number }> = [];
  const pairs: Record<string, string> = { ')': '(', ']': '[', '}': '{' };

  lines.forEach((line, idx) => {
    const lineNum = idx + 1;
    const trimmed = line.trim();

    for (const ch of line) {
      if (ch === '(' || ch === '[' || ch === '{') {
        stack.push({ char: ch, line: lineNum });
      } else if (ch === ')' || ch === ']' || ch === '}') {
        const top = stack.pop();
        if (!top || top.char !== pairs[ch]) {
          issues.push({
            line: lineNum,
            severity: 'error',
            message: `Delimitador '${ch}' sin apertura correspondiente.`,
          });
        }
      }
    }

    // Detect C++ class/struct missing semicolon at closing brace
    if (
      (source.endsWith('.cpp') || source.endsWith('.h') || source.endsWith('.hpp')) &&
      trimmed === '}'
    ) {
      // Look backwards for a top-level class/struct declaration
      let insideClass = false;
      for (let j = idx - 1; j >= 0; j--) {
        const prev = lines[j].trim();
        if (/^(class|struct)\s+\w+/.test(prev)) {
          insideClass = true;
          break;
        }
        if (/^(int|void|bool|double|size_t|std::)\s+\w+\s*\(/.test(prev) && !lines[j].startsWith('  ')) {
          break;
        }
      }
      if (insideClass && !line.startsWith('  ')) {
        issues.push({
          line: lineNum,
          severity: 'error',
          message: "Falta punto y coma (';') al cierre de la definición de clase o struct.",
        });
      }
    }
  });

  for (const unclosed of stack) {
    issues.push({
      line: unclosed.line,
      severity: 'error',
      message: `Delimitador '${unclosed.char}' abierto sin cerrar.`,
    });
  }

  if (source.endsWith('.json')) {
    try {
      JSON.parse(content);
    } catch (err) {
      issues.push({
        line: 1,
        severity: 'error',
        message: `JSON inválido: ${(err as Error).message}`,
      });
    }
  }

  return {
    source,
    lineCount: lines.length,
    issues,
    summary:
      issues.length === 0
        ? `Análisis estático completado en ${source}: sin anomalías sintácticas detectadas.`
        : `Se detectaron ${issues.length} anomalía(s) en ${source}.`,
  };
}
