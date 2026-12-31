import fs from 'fs';
import os from 'os';
import type { CpuCoreMetric, ProcessMetric, TelemetrySnapshot } from '../src/types/jasper.ts';

interface CpuSample {
  idle: number;
  total: number;
}

let prevCpuSamples: CpuSample[] | null = null;

function captureCpuSamples(): CpuSample[] {
  return os.cpus().map((cpu) => {
    const { user, nice, sys, idle, irq } = cpu.times;
    const total = user + nice + sys + idle + irq;
    return { idle, total };
  });
}

// Initialize baseline sample on module load
prevCpuSamples = captureCpuSamples();

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function bytesToGb(bytes: number): number {
  return round2(bytes / (1024 * 1024 * 1024));
}

function bytesToMb(bytes: number): number {
  return round2(bytes / (1024 * 1024));
}

function readDiskStats(): TelemetrySnapshot['disk'] {
  try {
    const stat = fs.statfsSync(process.cwd());
    const blockSize = stat.bsize || 4096;
    const totalBytes = stat.blocks * blockSize;
    const freeBytes = stat.bavail * blockSize;
    const usedBytes = Math.max(0, totalBytes - freeBytes);
    const usagePercent = totalBytes > 0 ? round2((usedBytes / totalBytes) * 100) : 0;
    return {
      totalGb: bytesToGb(totalBytes),
      usedGb: bytesToGb(usedBytes),
      freeGb: bytesToGb(freeBytes),
      usagePercent,
      mount: process.cwd(),
    };
  } catch {
    return {
      totalGb: 0,
      usedGb: 0,
      freeGb: 0,
      usagePercent: 0,
      mount: process.cwd(),
    };
  }
}

function readLinuxProcesses(): ProcessMetric[] {
  const results: ProcessMetric[] = [];
  try {
    if (process.platform === 'linux' && fs.existsSync('/proc')) {
      const entries = fs.readdirSync('/proc');
      const pageSizeKb = 4;
      for (const entry of entries) {
        if (!/^\d+$/.test(entry)) continue;
        const pid = Number(entry);
        try {
          const statRaw = fs.readFileSync(`/proc/${pid}/stat`, 'utf8');
          const rparen = statRaw.lastIndexOf(')');
          if (rparen === -1) continue;
          const lparen = statRaw.indexOf('(');
          const name = statRaw.slice(lparen + 1, rparen);
          const fields = statRaw.slice(rparen + 2).trim().split(/\s+/);
          const stateCode = fields[0] || 'S';
          const utime = Number(fields[11] || 0);
          const stime = Number(fields[12] || 0);
          const rssPages = Number(fields[21] || 0);
          const memoryMb = round2((rssPages * pageSizeKb) / 1024);

          const stateMap: Record<string, string> = {
            R: 'Ejecución',
            S: 'En espera',
            D: 'E/S disco',
            Z: 'Zombi',
            T: 'Detenido',
          };

          const totalTicks = utime + stime;
          const uptimeSec = Math.max(1, os.uptime());
          const approxCpu = round2(Math.min(100, (totalTicks / 100 / uptimeSec) * 100));

          if (memoryMb > 0.2 || pid === process.pid) {
            results.push({
              pid,
              name,
              cpuPercent: approxCpu,
              memoryMb,
              state: stateMap[stateCode] || stateCode,
            });
          }
        } catch {
          // Process may exit mid-scan or lack permissions
        }
      }
    }
  } catch {
    // Fallback below
  }

  if (results.length === 0) {
    const mem = process.memoryUsage();
    results.push({
      pid: process.pid,
      name: 'node (J.A.S.P.E.R. core)',
      cpuPercent: round2((os.loadavg()[0] / Math.max(1, os.cpus().length)) * 100),
      memoryMb: bytesToMb(mem.rss),
      state: 'Ejecución',
    });
  }

  return results
    .sort((a, b) => b.memoryMb - a.memoryMb)
    .slice(0, 14);
}

export function collectSystemTelemetry(): TelemetrySnapshot {
  const cpus = os.cpus();
  const currentSamples = captureCpuSamples();
  const perCore: CpuCoreMetric[] = [];

  let totalDeltaIdle = 0;
  let totalDeltaAll = 0;

  for (let i = 0; i < cpus.length; i++) {
    const prev = prevCpuSamples?.[i];
    const curr = currentSamples[i];
    let coreUsage = 0;

    if (prev && curr && curr.total > prev.total) {
      const dTotal = curr.total - prev.total;
      const dIdle = curr.idle - prev.idle;
      coreUsage = round2(Math.max(0, Math.min(100, ((dTotal - dIdle) / dTotal) * 100)));
      totalDeltaIdle += dIdle;
      totalDeltaAll += dTotal;
    } else if (curr && curr.total > 0) {
      coreUsage = round2(Math.max(0, Math.min(100, ((curr.total - curr.idle) / curr.total) * 100)));
    }

    perCore.push({
      core: i,
      model: cpus[i].model.trim(),
      speedMhz: cpus[i].speed,
      usagePercent: coreUsage,
    });
  }

  prevCpuSamples = currentSamples;

  let overallCpu = 0;
  if (totalDeltaAll > 0) {
    overallCpu = round2(Math.max(0, Math.min(100, ((totalDeltaAll - totalDeltaIdle) / totalDeltaAll) * 100)));
  } else if (perCore.length > 0) {
    overallCpu = round2(perCore.reduce((sum, c) => sum + c.usagePercent, 0) / perCore.length);
  }

  const totalMem = os.totalmem();
  const freeMem = os.freemem();
  const usedMem = Math.max(0, totalMem - freeMem);
  const memPct = totalMem > 0 ? round2((usedMem / totalMem) * 100) : 0;

  const load = os.loadavg();
  const memUsage = process.memoryUsage();

  return {
    timestamp: new Date().toISOString(),
    hostname: os.hostname(),
    platform: os.platform(),
    release: os.release(),
    arch: os.arch(),
    uptimeSeconds: Math.floor(os.uptime()),
    cpu: {
      model: cpus[0]?.model?.trim() || 'CPU estándar',
      cores: cpus.length,
      usagePercent: overallCpu,
      loadAvg: [round2(load[0]), round2(load[1]), round2(load[2])],
      perCore,
    },
    memory: {
      totalGb: bytesToGb(totalMem),
      usedGb: bytesToGb(usedMem),
      freeGb: bytesToGb(freeMem),
      usagePercent: memPct,
    },
    disk: readDiskStats(),
    runtime: {
      nodeVersion: process.version,
      pid: process.pid,
      rssMb: bytesToMb(memUsage.rss),
      heapUsedMb: bytesToMb(memUsage.heapUsed),
      heapTotalMb: bytesToMb(memUsage.heapTotal),
    },
    processes: readLinuxProcesses(),
  };
}
