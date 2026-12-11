export interface CacheStatus {
  model: string;
  artifact: string;
  path: string;
  verified: boolean;
  bytes: number;
  sha256: string;
  license: string;
}

export interface CacheVerifyReport {
  verified_count: number;
  corrupt_count: number;
  orphaned_count: number;
  verified: { artifact: string; sha256: string }[];
  corrupt: { artifact: string; path: string }[];
  orphaned: string[];
}

export interface CachePruneReport {
  dry_run: boolean;
  would_remove: string[];
  removed_count: number;
  removed: string[];
}

export interface CacheImportReport {
  imported_count: number;
  imported: { artifact: string; sha256: string }[];
}

export function cacheStatus(model: string, cacheDir: string, options?: { library?: string }): CacheStatus;
export function installTokenizer(
  model: string,
  cacheDir: string,
  options?: { file?: string; token?: string; library?: string },
): Promise<string>;
export function verifyCache(cacheDir: string, options?: { library?: string }): CacheVerifyReport;
/** Preserve unrelated names and nonempty directories. Set dryRun to preview candidates. */
export function pruneCache(cacheDir: string, options?: { library?: string; dryRun?: boolean }): CachePruneReport;
export function importBundle(
  bundlePath: string,
  cacheDir: string,
  options?: { library?: string },
): CacheImportReport;
