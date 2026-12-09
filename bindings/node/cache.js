import { createHash, randomBytes } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { artifacts, modelInfo } from './index.js';

const HF_PREFIX = 'https://huggingface.co/';

function artifactDownloadUrl(repo, pin) {
  if (pin.url) return pin.url;
  if (pin.revision) return `${HF_PREFIX}${repo}/resolve/${pin.revision}/tokenizer.json`;
  return null;
}

function resolvePin(model, { library } = {}) {
  const info = modelInfo(model, { library });
  const repo = info.artifact;
  if (!repo) throw new Error(`${info.id} does not require an external tokenizer artifact`);
  const pin = artifacts({ library })[repo];
  if (!pin) throw new Error(`missing artifact metadata for ${repo}`);
  return { modelId: info.id, repo, pin };
}

function verifyFile(path, expectedBytes, expectedSha) {
  const st = statSync(path, { throwIfNoEntry: false });
  if (!st || !st.isFile()) return false;
  const data = readFileSync(path);
  return data.byteLength === expectedBytes && createHash('sha256').update(data).digest('hex') === expectedSha;
}

export function cacheStatus(model, cacheDir, { library } = {}) {
  const { modelId, repo, pin } = resolvePin(model, { library });
  const dest = join(cacheDir, pin.sha256);
  return {
    model: modelId,
    artifact: repo,
    path: dest,
    verified: verifyFile(dest, pin.bytes, pin.sha256),
    bytes: pin.bytes,
    sha256: pin.sha256,
    license: pin.license,
  };
}

export async function installTokenizer(model, cacheDir, { file, token, library } = {}) {
  const { repo, pin } = resolvePin(model, { library });
  mkdirSync(cacheDir, { recursive: true });
  const dest = join(cacheDir, pin.sha256);
  if (verifyFile(dest, pin.bytes, pin.sha256)) return dest;

  let raw;
  if (file) {
    raw = readFileSync(file);
  } else {
    const url = artifactDownloadUrl(repo, pin);
    if (!url) {
      throw new Error(`${repo} has no public download URL; supply { file } to install from a local artifact`);
    }
    const headers = { 'User-Agent': 'lexcount-node-cache' };
    const auth = token ?? process.env.HF_TOKEN;
    if (auth && url.startsWith(HF_PREFIX)) headers.Authorization = `Bearer ${auth}`;
    const resp = await fetch(url, { headers });
    if (!resp.ok) throw new Error(`download failed for ${repo}: HTTP ${resp.status}`);
    raw = Buffer.from(await resp.arrayBuffer());
  }

  const actualSha = createHash('sha256').update(raw).digest('hex');
  if (raw.byteLength !== pin.bytes || actualSha !== pin.sha256) {
    throw new Error(`checksum mismatch for ${repo}: expected ${pin.bytes} bytes (${pin.sha256}), got ${raw.byteLength} bytes (${actualSha})`);
  }

  const tmp = join(cacheDir, `.lexcount-${process.pid}-${randomBytes(8).toString('hex')}.tmp`);
  try {
    writeFileSync(tmp, raw, { flag: 'wx' });
    renameSync(tmp, dest);
  } catch (err) {
    try { unlinkSync(tmp); } catch {}
    throw err;
  }
  return dest;
}

export function verifyCache(cacheDir, { library } = {}) {
  const bySha = new Map(Object.entries(artifacts({ library })).map(([repo, pin]) => [pin.sha256, { repo, pin }]));
  const verified = [];
  const corrupt = [];
  const orphaned = [];
  if (existsSync(cacheDir)) {
    for (const entry of readdirSync(cacheDir, { withFileTypes: true })) {
      if (!entry.isFile()) continue;
      const full = join(cacheDir, entry.name);
      const match = bySha.get(entry.name);
      if (!match) {
        orphaned.push(full);
      } else if (verifyFile(full, match.pin.bytes, match.pin.sha256)) {
        verified.push({ artifact: match.repo, sha256: entry.name });
      } else {
        corrupt.push({ artifact: match.repo, path: full });
      }
    }
  }
  return {
    verified_count: verified.length,
    corrupt_count: corrupt.length,
    orphaned_count: orphaned.length,
    verified,
    corrupt,
    orphaned,
  };
}

export function pruneCache(cacheDir, { library } = {}) {
  const report = verifyCache(cacheDir, { library });
  const removed = [];
  for (const item of report.corrupt) {
    if (existsSync(item.path)) unlinkSync(item.path);
    removed.push(item.path);
  }
  for (const path of report.orphaned) {
    if (existsSync(path)) unlinkSync(path);
    removed.push(path);
  }
  return { removed_count: removed.length, removed };
}
