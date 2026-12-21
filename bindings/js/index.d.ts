export type Mode = "balanced" | "fast" | "full" | "tiny" | "selective";
export type V1Mode = "balanced" | "fast" | "full" | "tiny";
export interface Estimate {
  readonly tokens: number;
  readonly quality: "estimate";
  readonly method: "tocolo-light-v1" | "tocolo-light-v3";
  readonly family: string;
  readonly mode: Mode;
  readonly sampledBytes: number;
  readonly totalBytes: number;
  readonly sampled: boolean;
}
export interface EstimatorOptions {
  readonly strict?: boolean;
}
export declare class Estimator {
  constructor(model?: string, mode?: Mode, options?: EstimatorOptions);
  static forModel(model: string, mode?: Mode): Estimator;
  readonly family: string;
  readonly mode: Mode;
  tokens(text: string | Uint8Array): number;
  tokensBatch(texts: Iterable<string | Uint8Array>): number[];
  estimate(text: string | Uint8Array): Estimate;
  fits(text: string | Uint8Array, maxTokens: number): boolean;
  prefixWithinTokens(text: string | Uint8Array, maxTokens: number): number;
  truncate(text: string, maxTokens: number): string;
  truncate(text: Uint8Array, maxTokens: number): Uint8Array;
  chunks(text: string, maxTokens: number): IterableIterator<string>;
  stream(): Stream;
  resume(prefix: string | Uint8Array, knownTokens: number): Stream;
  prepare(text: string | Uint8Array): Fragment;
}
export declare class Stream {
  constructor(model?: string);
  static forModel(model: string): Stream;
  static resume(prefix: string | Uint8Array, knownTokens: number, model?: string, options?: EstimatorOptions): Stream;
  static resumeForModel(prefix: string | Uint8Array, knownTokens: number, model: string): Stream;
  readonly family: string;
  copy(): Stream;
  push(chunk: string | Uint8Array): number;
  tokens(): number;
}
export declare class Fragment {
  constructor(text: string | Uint8Array, model?: string);
  static forModel(text: string | Uint8Array, model: string): Fragment;
  readonly family: string;
  join(other: Fragment): Fragment;
  splice(insert: string | Uint8Array, suffix: Fragment): number;
  tokens(): number;
  averagedTokens(): number;
}
export declare class V1Estimator {
  constructor(model?: string, mode?: V1Mode);
  readonly family: string;
  readonly mode: V1Mode;
  tokens(text: string | Uint8Array): number;
  estimate(text: string | Uint8Array): Estimate;
}
export declare function estimate(text: string | Uint8Array, model?: string, mode?: Mode, options?: EstimatorOptions): Estimate;
export declare function tokens(text: string | Uint8Array, model?: string, mode?: Mode, options?: EstimatorOptions): number;
export declare function estimateV1(text: string | Uint8Array, model?: string, mode?: V1Mode): Estimate;
export declare function families(): string[];
