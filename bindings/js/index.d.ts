export type Mode = "balanced" | "fast" | "full" | "tiny";
export type V3Mode = "balanced" | "fast" | "full" | "tiny" | "selective";
export interface Estimate {
  readonly tokens: number;
  readonly quality: "estimate";
  readonly method: "tocolo-light-v1" | "tocolo-light-v3";
  readonly family: string;
  readonly mode: Mode | V3Mode;
  readonly sampledBytes: number;
  readonly totalBytes: number;
  readonly sampled: boolean;
}
export declare class Estimator {
  constructor(model?: string, mode?: Mode);
  readonly family: string;
  readonly mode: Mode;
  tokens(text: string | Uint8Array): number;
  estimate(text: string | Uint8Array): Estimate;
}
export interface V3Options {
  readonly strict?: boolean;
}
export declare class V3Estimator {
  constructor(model?: string, mode?: V3Mode, options?: V3Options);
  static forModel(model: string, mode?: V3Mode): V3Estimator;
  readonly family: string;
  readonly mode: V3Mode;
  tokens(text: string | Uint8Array): number;
  tokensBatch(texts: Iterable<string | Uint8Array>): number[];
  estimate(text: string | Uint8Array): Estimate;
  fits(text: string | Uint8Array, maxTokens: number): boolean;
  prefixWithinTokens(text: string | Uint8Array, maxTokens: number): number;
  truncate(text: string, maxTokens: number): string;
  truncate(text: Uint8Array, maxTokens: number): Uint8Array;
  chunks(text: string, maxTokens: number): IterableIterator<string>;
  stream(): V3Stream;
  resume(prefix: string | Uint8Array, knownTokens: number): V3Stream;
  prepare(text: string | Uint8Array): V3Fragment;
}
export declare class V3Stream {
  constructor(model?: string);
  static forModel(model: string): V3Stream;
  static resume(prefix: string | Uint8Array, knownTokens: number, model?: string, options?: V3Options): V3Stream;
  static resumeForModel(prefix: string | Uint8Array, knownTokens: number, model: string): V3Stream;
  readonly family: string;
  copy(): V3Stream;
  push(chunk: string | Uint8Array): number;
  tokens(): number;
}
export declare class V3Fragment {
  constructor(text: string | Uint8Array, model?: string);
  static forModel(text: string | Uint8Array, model: string): V3Fragment;
  readonly family: string;
  join(other: V3Fragment): V3Fragment;
  splice(insert: string | Uint8Array, suffix: V3Fragment): number;
  tokens(): number;
  averagedTokens(): number;
}
export declare function estimate(text: string | Uint8Array, model?: string, mode?: Mode): Estimate;
export declare function estimateV3(text: string | Uint8Array, model?: string, mode?: V3Mode, options?: V3Options): Estimate;
export declare function tokensV3(text: string | Uint8Array, model?: string, mode?: V3Mode, options?: V3Options): number;
export declare function families(): string[];
