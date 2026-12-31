import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import {
  executeLocalTool,
  getAuditLog,
  resolveLocalConfirmation,
} from './server/localTools.ts';
import {
  buildJasperProjectZip,
  listJasperProjectFiles,
  readJasperProjectFile,
} from './server/projectBundle.ts';
import { collectSystemTelemetry } from './server/telemetry.ts';
import {
  ensureWorkspaceInitialized,
  listWorkspaceFiles,
  readWorkspaceFile,
  writeWorkspaceFile,
} from './server/workspace.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  ensureWorkspaceInitialized();

  const app = express();
  const port = Number(process.env.PORT) || 3000;

  app.use(express.json({ limit: '15mb' }));

  // Live local host telemetry
  app.get('/api/telemetry', (_req, res) => {
    try {
      res.json(collectSystemTelemetry());
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // Confined local workspace file listing
  app.get('/api/workspace/files', (req, res) => {
    try {
      const subPath = typeof req.query.path === 'string' ? req.query.path : '';
      res.json({ files: listWorkspaceFiles(subPath, true) });
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  // Read specific workspace file
  app.get('/api/workspace/file', (req, res) => {
    try {
      const filePath = typeof req.query.path === 'string' ? req.query.path : '';
      if (!filePath) {
        res.status(400).json({ error: 'Parámetro "path" requerido.' });
        return;
      }
      res.json(readWorkspaceFile(filePath));
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  // Save workspace file directly from Workspace Explorer
  app.put('/api/workspace/file', (req, res) => {
    try {
      const { path: filePath, content } = req.body ?? {};
      if (typeof filePath !== 'string' || typeof content !== 'string') {
        res.status(400).json({ error: 'Campos "path" y "content" requeridos.' });
        return;
      }
      if (content.length > 512 * 1024) {
        res.status(413).json({ error: 'El contenido excede el límite seguro de 512 KB.' });
        return;
      }
      res.json(writeWorkspaceFile(filePath, content));
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  // Tool & security audit log
  app.get('/api/audit', (_req, res) => {
    res.json({ entries: getAuditLog() });
  });

  // Execute a local J.A.S.P.E.R. tool requested by local Ollama (qwen3-vl:8b)
  app.post('/api/tools/execute', (req, res) => {
    try {
      const { sessionId, toolName, args } = req.body ?? {};
      if (typeof sessionId !== 'string' || !sessionId.trim() || typeof toolName !== 'string') {
        res.status(400).json({ error: 'sessionId y toolName son requeridos.' });
        return;
      }
      const safeArgs =
        args && typeof args === 'object' && !Array.isArray(args)
          ? (args as Record<string, unknown>)
          : {};
      const result = executeLocalTool({
        sessionId: sessionId.trim(),
        toolName: toolName.trim(),
        args: safeArgs,
      });
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  // Explicit confirmation gate for blocked destructive/mutating tools
  app.post('/api/confirm-action', (req, res) => {
    try {
      const { token, sessionId, approved } = req.body ?? {};
      if (
        typeof token !== 'string' ||
        typeof sessionId !== 'string' ||
        typeof approved !== 'boolean'
      ) {
        res.status(400).json({ error: 'Parámetros de confirmación inválidos.' });
        return;
      }
      res.json(resolveLocalConfirmation({ token, sessionId, approved }));
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  // Modular jasper_local Python + QLoRA project endpoints
  app.get('/api/project/files', (_req, res) => {
    try {
      res.json({ files: listJasperProjectFiles() });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/project/file', (req, res) => {
    try {
      const filePath = typeof req.query.path === 'string' ? req.query.path : '';
      if (!filePath) {
        res.status(400).json({ error: 'Parámetro "path" requerido.' });
        return;
      }
      res.json(readJasperProjectFile(filePath));
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.get('/api/project/zip', (_req, res) => {
    try {
      const zipBuffer = buildJasperProjectZip();
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader('Content-Disposition', 'attachment; filename="jasper_local.zip"');
      res.send(zipBuffer);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  // Mount Vite middleware in dev or serve built assets in production
  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(__dirname, 'dist');

  if (!isProd || !fs.existsSync(distDir)) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`J.A.S.P.E.R. local server listening on http://0.0.0.0:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Error al iniciar el servidor local de J.A.S.P.E.R.:', err);
  process.exit(1);
});
