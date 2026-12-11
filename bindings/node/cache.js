import { createHash, randomBytes } from 'node:crypto';
import {
  closeSync,
  constants as fsConstants,
  fstatSync,
  lstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
  writeSync,
} from 'node:fs';
import { join } from 'node:path';
import { artifacts, modelInfo } from './index.js';

const BUNDLE_MAGIC = Buffer.from('LXCB0001', 'ascii');
const HF_PREFIX = 'https://huggingface.co/';
const TEMP_PREFIX = '.lexcount-tmp-';
const CHUNK_SIZE = 65_536;
const MAX_REDIRECTS = 5;
const MAX_HF_TOKEN_BYTES = 8192;
const STALE_TEMP_MS = 3_600_000;
const DOWNLOAD_TIMEOUT_MS = 120_000;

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

function writeAllSync(fd, buf) {
  let off = 0;
  while (off < buf.byteLength) {
    const written = writeSync(fd, buf, off, buf.byteLength - off);
    if (written <= 0) throw new Error('short write while staging cache artifact');
    off += written;
  }
}

function atomicRenameVerified(tmp, dest, expectedBytes, expectedSha) {
  try {
    renameSync(tmp, dest);
  } catch (err) {
    if ((err?.code === 'EPERM' || err?.code === 'EACCES') && verifyFile(dest, expectedBytes, expectedSha)) {
      try { unlinkSync(tmp); } catch {}
      return;
    }
    throw err;
  }
}

function verifyFile(path, expectedBytes, expectedSha) {
  let st;
  try {
    st = lstatSync(path, { throwIfNoEntry: false });
  } catch {
    return false;
  }
  if (!st || !st.isFile() || st.size !== expectedBytes) return false;
  const hash = createHash('sha256');
  const buf = Buffer.allocUnsafe(CHUNK_SIZE);
  let fd;
  try {
    fd = openSync(
      path,
      fsConstants.O_RDONLY | (fsConstants.O_NOFOLLOW || 0) | (fsConstants.O_NONBLOCK || 0),
    );
  } catch {
    return false;
  }
  let total = 0;
  try {
    const fst = fstatSync(fd);
    if (!fst.isFile() || fst.size !== expectedBytes) return false;
    while (true) {
      const n = readSync(fd, buf, 0, buf.length, null);
      if (n === 0) break;
      total += n;
      if (total > expectedBytes) return false;
      hash.update(buf.subarray(0, n));
    }
  } catch {
    return false;
  } finally {
    try { closeSync(fd); } catch {}
  }
  return total === expectedBytes && hash.digest('hex') === expectedSha;
}

function makeTempPath(cacheDir) {
  return join(cacheDir, `${TEMP_PREFIX}${process.pid}-${randomBytes(8).toString('hex')}`);
}

async function fetchHttpsSafe(url, headers) {
  let currentUrl = url;
  const currentHeaders = { ...headers };
  const deadline = Date.now() + DOWNLOAD_TIMEOUT_MS;
  for (let hops = 0; hops <= MAX_REDIRECTS; hops++) {
    const parsed = new URL(currentUrl);
    if (parsed.protocol !== 'https:') {
      throw new Error(`refusing non-HTTPS URL: ${parsed.protocol}`);
    }
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) {
      throw new Error('download timed out across redirects');
    }
    const resp = await fetch(currentUrl, {
      headers: currentHeaders,
      redirect: 'manual',
      signal: AbortSignal.timeout(remainingMs),
    });
    if (resp.status >= 300 && resp.status < 400) {
      const loc = resp.headers.get('location');
      if (!loc) throw new Error(`redirect HTTP ${resp.status} missing Location header`);
      if (hops === MAX_REDIRECTS) throw new Error('too many redirects');
      const next = new URL(loc, currentUrl);
      if (next.protocol !== 'https:') {
        throw new Error(`refusing non-HTTPS redirect to ${next.protocol}`);
      }
      if (next.host.toLowerCase() !== parsed.host.toLowerCase()) {
        for (const k of Object.keys(currentHeaders)) {
          if (k.toLowerCase() === 'authorization') delete currentHeaders[k];
        }
      }
      await resp.body?.cancel().catch(() => {});
      currentUrl = next.toString();
      continue;
    }
    return resp;
  }
  throw new Error('too many redirects');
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

  const tmp = makeTempPath(cacheDir);
  const hash = createHash('sha256');
  let total = 0;
  let outFd = null;
  let createdTmp = false;
  try {
    if (file !== undefined && file !== null) {
      const srcFd = openSync(file, fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK || 0));
      const buf = Buffer.allocUnsafe(CHUNK_SIZE);
      try {
        const st = fstatSync(srcFd);
        if (!st.isFile()) {
          throw new Error(`artifact source is not a regular file: ${file}`);
        }
        if (st.size !== pin.bytes) {
          throw new Error(`length mismatch for ${repo}: expected ${pin.bytes} bytes, got ${st.size}`);
        }
        outFd = openSync(tmp, 'wx', 0o600);
        createdTmp = true;
        while (true) {
          const n = readSync(srcFd, buf, 0, buf.length, null);
          if (n === 0) break;
          total += n;
          if (total > pin.bytes) {
            throw new Error(`file size exceeded pinned ${pin.bytes} bytes for ${repo}`);
          }
          const slice = buf.subarray(0, n);
          hash.update(slice);
          writeAllSync(outFd, slice);
        }
      } finally {
        closeSync(srcFd);
      }
    } else {
      const url = artifactDownloadUrl(repo, pin);
      if (!url) {
        throw new Error(`${repo} has no public download URL; supply { file } to install from a local artifact`);
      }
      const headers = { 'User-Agent': 'lexcount-node-cache' };
      const auth = token !== undefined ? token : process.env.HF_TOKEN;
      if (auth && url.startsWith(HF_PREFIX)) {
        if (/[\x00-\x1f\x7f]/.test(auth)) throw new Error('HF_TOKEN must not contain control characters');
        if (Buffer.byteLength(auth, 'utf8') > MAX_HF_TOKEN_BYTES) {
          throw new Error(`HF_TOKEN exceeds ${MAX_HF_TOKEN_BYTES} bytes`);
        }
        headers.Authorization = `Bearer ${auth}`;
      }
      const resp = await fetchHttpsSafe(url, headers);
      if (!resp.ok) {
        await resp.body?.cancel?.().catch(() => {});
        throw new Error(`download failed for ${repo}: HTTP ${resp.status}`);
      }
      if (!resp.body) throw new Error(`empty response body for ${repo}`);
      outFd = openSync(tmp, 'wx', 0o600);
      createdTmp = true;
      const reader = resp.body.getReader();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          total += value.byteLength;
          if (total > pin.bytes) {
            await reader.cancel().catch(() => {});
            throw new Error(`download size exceeded pinned ${pin.bytes} bytes for ${repo}`);
          }
          hash.update(value);
          writeAllSync(outFd, value);
        }
      } finally {
        reader.releaseLock();
      }
    }
    closeSync(outFd);
    outFd = null;

    const actualSha = hash.digest('hex');
    if (total !== pin.bytes || actualSha !== pin.sha256) {
      throw new Error(`checksum mismatch for ${repo}: expected ${pin.bytes} bytes (${pin.sha256}), got ${total} bytes (${actualSha})`);
    }
    atomicRenameVerified(tmp, dest, pin.bytes, pin.sha256);
  } catch (err) {
    if (outFd !== null) {
      try { closeSync(outFd); } catch {}
    }
    if (createdTmp) {
      try { unlinkSync(tmp); } catch {}
    }
    throw err;
  }
  return dest;
}

export function verifyCache(cacheDir, { library } = {}) {
  const bySha = new Map(Object.entries(artifacts({ library })).map(([repo, pin]) => [pin.sha256, { repo, pin }]));
  const verified = [];
  const corrupt = [];
  const orphaned = [];
  if (statSync(cacheDir, { throwIfNoEntry: false })?.isDirectory()) {
    for (const name of readdirSync(cacheDir).sort()) {
      if (name.startsWith(TEMP_PREFIX)) continue;
      const full = join(cacheDir, name);
      let st;
      try {
        st = lstatSync(full, { throwIfNoEntry: false });
      } catch {
        continue;
      }
      if (!st) continue;
      const match = bySha.get(name);
      if (!st.isFile() && !st.isSymbolicLink()) {
        if (match) corrupt.push({ artifact: match.repo, path: full });
        continue;
      }
      if (!match) {
        orphaned.push(full);
      } else if (!st.isSymbolicLink() && verifyFile(full, match.pin.bytes, match.pin.sha256)) {
        verified.push({ artifact: match.repo, sha256: name });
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
  const bySha = new Map(Object.entries(artifacts({ library })).map(([repo, pin]) => [pin.sha256, { repo, pin }]));
  const removed = [];
  const nowMs = Date.now();
  if (statSync(cacheDir, { throwIfNoEntry: false })?.isDirectory()) {
    for (const name of readdirSync(cacheDir).sort()) {
      const full = join(cacheDir, name);
      let st;
      try {
        st = lstatSync(full, { throwIfNoEntry: false });
      } catch {
        continue;
      }
      if (!st) continue;
      if (name.startsWith(TEMP_PREFIX)) {
        if ((st.isFile() || st.isSymbolicLink()) && (nowMs - st.mtimeMs) >= STALE_TEMP_MS) {
          try {
            unlinkSync(full);
            removed.push(full);
          } catch (err) {
            if (err?.code !== 'ENOENT' && err?.code !== 'EISDIR') throw err;
          }
        }
        continue;
      }
      const match = bySha.get(name);
      if (!st.isFile() && !st.isSymbolicLink()) {
        if (match && st.isDirectory()) {
          rmSync(full, { recursive: true, force: true });
          removed.push(full);
        }
        continue;
      }
      const shouldRemove = !match || st.isSymbolicLink() || !verifyFile(full, match.pin.bytes, match.pin.sha256);
      if (!shouldRemove) continue;
      try {
        unlinkSync(full);
        removed.push(full);
      } catch (err) {
        if (err?.code === 'ENOENT' || err?.code === 'EISDIR') continue;
        if ((err?.code === 'EPERM' || err?.code === 'EACCES') && match && verifyFile(full, match.pin.bytes, match.pin.sha256)) {
          continue;
        }
        throw err;
      }
    }
  }
  return { removed_count: removed.length, removed };
}

function readExactFd(fd, len, errMsg) {
  const buf = Buffer.allocUnsafe(len);
  let off = 0;
  while (off < len) {
    const n = readSync(fd, buf, off, len - off, null);
    if (n === 0) throw new Error(errMsg);
    off += n;
  }
  return buf;
}

export function importBundle(bundlePath, cacheDir, { library } = {}) {
  const bySha = new Map(Object.entries(artifacts({ library })).map(([repo, pin]) => [pin.sha256, { repo, pin }]));
  mkdirSync(cacheDir, { recursive: true });
  const staged = [];
  const seen = new Set();
  let inFd = null;
  try {
    inFd = openSync(bundlePath, fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK || 0));
    if (!fstatSync(inFd).isFile()) {
      throw new Error(`bundle path is not a regular file: ${bundlePath}`);
    }
    const header = readExactFd(inFd, 12, 'invalid Lexcount bundle header');
    if (!header.subarray(0, 8).equals(BUNDLE_MAGIC)) {
      throw new Error('invalid Lexcount bundle header');
    }
    const count = header.readUInt32LE(8);
    if (count > bySha.size) {
      throw new Error(`bundle entry count ${count} exceeds known artifact registry size`);
    }
    const chunkBuf = Buffer.allocUnsafe(CHUNK_SIZE);
    for (let i = 0; i < count; i++) {
      const meta = readExactFd(inFd, 72, 'truncated Lexcount bundle');
      const shaBytes = meta.subarray(0, 64);
      for (let j = 0; j < 64; j++) {
        if (shaBytes[j] >= 0x80) {
          throw new Error('non-ASCII digest in Lexcount bundle');
        }
      }
      const sha = shaBytes.toString('utf8');
      const lenBig = meta.readBigUInt64LE(64);
      if (lenBig > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new Error(`bundle entry length overflow for ${sha}`);
      }
      const len = Number(lenBig);
      if (seen.has(sha)) throw new Error(`bundle contains duplicate artifact digest ${sha}`);
      seen.add(sha);
      const match = bySha.get(sha);
      if (!match) throw new Error(`bundle contains unknown artifact digest ${sha}`);
      const { repo, pin } = match;
      if (len !== pin.bytes) throw new Error(`length mismatch in bundle for ${repo}`);

      const tmp = makeTempPath(cacheDir);
      const hash = createHash('sha256');
      let remaining = len;
      const outFd = openSync(tmp, 'wx', 0o600);
      staged.push({ repo, sha, bytes: pin.bytes, tmp });
      try {
        while (remaining > 0) {
          const want = Math.min(CHUNK_SIZE, remaining);
          const n = readSync(inFd, chunkBuf, 0, want, null);
          if (n === 0) throw new Error(`truncated Lexcount bundle payload for ${repo}`);
          const slice = chunkBuf.subarray(0, n);
          hash.update(slice);
          writeAllSync(outFd, slice);
          remaining -= n;
        }
      } finally {
        closeSync(outFd);
      }
      if (hash.digest('hex') !== sha) {
        throw new Error(`checksum mismatch in bundle for ${repo}`);
      }
    }
    const trailing = Buffer.allocUnsafe(1);
    if (readSync(inFd, trailing, 0, 1, null) !== 0) {
      throw new Error('unexpected trailing bytes in Lexcount bundle');
    }
    closeSync(inFd);
    inFd = null;

    const imported = [];
    for (const { repo, sha, bytes, tmp } of staged) {
      atomicRenameVerified(tmp, join(cacheDir, sha), bytes, sha);
      imported.push({ artifact: repo, sha256: sha });
    }
    return { imported_count: imported.length, imported };
  } catch (err) {
    if (inFd !== null) {
      try { closeSync(inFd); } catch {}
    }
    for (const { tmp } of staged) {
      try { unlinkSync(tmp); } catch {}
    }
    throw err;
  }
}
