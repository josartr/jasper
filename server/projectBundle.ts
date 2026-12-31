import fs from 'fs';
import path from 'path';

export const JASPER_PROJECT_ROOT = path.resolve(process.cwd(), 'jasper_local');

export interface ProjectFileMeta {
  path: string;
  name: string;
  sizeBytes: number;
  lineCount: number;
}

function resolveSafeProjectPath(relPath: string): string {
  const cleaned = relPath.replace(/^\/+/, '').trim();
  const resolved = path.resolve(JASPER_PROJECT_ROOT, cleaned);
  if (
    resolved !== JASPER_PROJECT_ROOT &&
    !resolved.startsWith(JASPER_PROJECT_ROOT + path.sep)
  ) {
    throw new Error(`Acceso denegado fuera de jasper_local/: ${relPath}`);
  }
  return resolved;
}

export function listJasperProjectFiles(): ProjectFileMeta[] {
  if (!fs.existsSync(JASPER_PROJECT_ROOT)) {
    return [];
  }

  const results: ProjectFileMeta[] = [];

  function walk(dir: string): void {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.name === '__pycache__' || entry.name === '.venv') continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else {
        const stat = fs.statSync(full);
        const content = fs.readFileSync(full, 'utf8');
        results.push({
          path: path.relative(JASPER_PROJECT_ROOT, full).replace(/\\/g, '/'),
          name: entry.name,
          sizeBytes: stat.size,
          lineCount: content.split('\n').length,
        });
      }
    }
  }

  walk(JASPER_PROJECT_ROOT);
  return results.sort((a, b) => a.path.localeCompare(b.path));
}

export function readJasperProjectFile(relPath: string): {
  path: string;
  content: string;
  lineCount: number;
  sizeBytes: number;
} {
  const full = resolveSafeProjectPath(relPath);
  if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) {
    throw new Error(`Archivo no encontrado en jasper_local/: ${relPath}`);
  }
  const content = fs.readFileSync(full, 'utf8');
  return {
    path: path.relative(JASPER_PROJECT_ROOT, full).replace(/\\/g, '/'),
    content,
    lineCount: content.split('\n').length,
    sizeBytes: fs.statSync(full).size,
  };
}

// Standard CRC32 table for zero-dependency ZIP archive generation (STORE mode)
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Buffer): number {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc = CRC_TABLE[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export function buildJasperProjectZip(): Buffer {
  const files = listJasperProjectFiles();
  const localParts: Buffer[] = [];
  const centralParts: Buffer[] = [];
  let offset = 0;

  for (const meta of files) {
    const full = resolveSafeProjectPath(meta.path);
    const data = fs.readFileSync(full);
    const archivePath = `jasper_local/${meta.path}`;
    const nameBuf = Buffer.from(archivePath, 'utf8');
    const checksum = crc32(data);

    // Local file header (30 bytes + filename)
    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(0x04034b50, 0); // signature
    localHeader.writeUInt16LE(20, 4); // version needed
    localHeader.writeUInt16LE(0x0800, 6); // UTF-8 flag
    localHeader.writeUInt16LE(0, 8); // compression: STORE
    localHeader.writeUInt16LE(0, 10); // mod time
    localHeader.writeUInt16LE(0, 12); // mod date
    localHeader.writeUInt32LE(checksum, 14);
    localHeader.writeUInt32LE(data.length, 18);
    localHeader.writeUInt32LE(data.length, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28); // extra len

    localParts.push(localHeader, nameBuf, data);

    // Central directory header (46 bytes + filename)
    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(0x02014b50, 0); // signature
    centralHeader.writeUInt16LE(20, 4); // version made by
    centralHeader.writeUInt16LE(20, 6); // version needed
    centralHeader.writeUInt16LE(0x0800, 8); // UTF-8 flag
    centralHeader.writeUInt16LE(0, 10); // STORE
    centralHeader.writeUInt16LE(0, 12);
    centralHeader.writeUInt16LE(0, 14);
    centralHeader.writeUInt32LE(checksum, 16);
    centralHeader.writeUInt32LE(data.length, 20);
    centralHeader.writeUInt32LE(data.length, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30);
    centralHeader.writeUInt16LE(0, 32);
    centralHeader.writeUInt16LE(0, 34);
    centralHeader.writeUInt16LE(0, 36);
    centralHeader.writeUInt32LE(0, 38);
    centralHeader.writeUInt32LE(offset, 42);

    centralParts.push(centralHeader, nameBuf);
    offset += localHeader.length + nameBuf.length + data.length;
  }

  const centralDirBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0); // EOCD signature
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(files.length, 8);
  eocd.writeUInt16LE(files.length, 10);
  eocd.writeUInt32LE(centralDirBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralDirBuf, eocd]);
}
