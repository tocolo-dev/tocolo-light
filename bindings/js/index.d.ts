export type Mode = "balanced" | "fast" | "full" | "tiny" | "selective";
export type V1Mode = "balanced" | "fast" | "full" | "tiny";
export type Detail = "auto" | "low" | "medium" | "high" | "original";
export type SplitBoundary = "char" | "word" | "line" | "paragraph";
export interface ChunkOptions {
  readonly overlapTokens?: number;
  readonly boundary?: SplitBoundary;
}
export interface ToolOverhead {
  readonly base: number;
  readonly perTool: number;
}
export interface ToolDefinition {
  readonly name?: string | null;
  readonly description?: string | null;
  readonly parameters?: string | Record<string, unknown> | null;
  readonly input_schema?: string | Record<string, unknown> | null;
  readonly function?: {
    readonly name?: string | null;
    readonly description?: string | null;
    readonly parameters?: string | Record<string, unknown> | null;
    readonly input_schema?: string | Record<string, unknown> | null;
  } | null;
}
export interface FitPlan {
  readonly keptLeading: number;
  readonly dropStart: number;
  readonly dropEnd: number;
  readonly droppedCount: number;
  readonly keptCount: number;
  readonly totalTokens: number;
}
export interface TokenRange {
  readonly low: number;
  readonly median: number;
  readonly high: number;
}
export interface ChatOverhead {
  readonly perMessage: number;
  readonly perName: number;
  readonly replyPrimer: number;
}
export interface ContentPart {
  readonly type?: string | null;
  readonly text?: string | Uint8Array | null;
  readonly [key: string]: unknown;
}
export interface ChatMessage {
  readonly role?: string | Uint8Array | null;
  readonly content?: string | Uint8Array | readonly ContentPart[] | null;
  readonly name?: string | Uint8Array | null;
}
export interface ChatEstimate {
  readonly tokens: number;
  readonly messageCount: number;
  readonly framingTokens: number;
  readonly totalBytes: number;
  readonly family: string;
  readonly mode: Mode;
  readonly quality: "estimate";
  readonly method: "tocolo-light-chat-v1";
}
export interface MediaCounts {
  readonly image: number;
  readonly audio: number;
  readonly video: number;
  readonly total: number;
  readonly clippedAudio: boolean;
  readonly method: "tocolo-light-media-v1";
}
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
  constructor(model?: string, mode?: Mode, options?: EstimatorOptions | null);
  static forModel(model: string, mode?: Mode): Estimator;
  readonly family: string;
  readonly mode: Mode;
  tokens(text: string | Uint8Array): number;
  tokensBatch(texts: Iterable<string | Uint8Array>): number[];
  estimate(text: string | Uint8Array): Estimate;
  fits(text: string | Uint8Array, maxTokens: number): boolean;
  prefixWithinTokens(text: string | Uint8Array, maxTokens: number, boundary?: SplitBoundary): number;
  truncate(text: string, maxTokens: number, boundary?: SplitBoundary): string;
  truncate(text: Uint8Array, maxTokens: number, boundary?: SplitBoundary): Uint8Array;
  truncate(text: string | Uint8Array, maxTokens: number, boundary?: SplitBoundary): string | Uint8Array;
  chunks(text: string, maxTokens: number, options?: ChunkOptions | null): IterableIterator<string>;
  stream(): Stream;
  resume(prefix: string | Uint8Array, knownTokens: number): Stream;
  prepare(text: string | Uint8Array): Fragment;
  chatOverhead(): ChatOverhead;
  chatEstimate(messages: Iterable<ChatMessage>): ChatEstimate;
  chatTokens(messages: Iterable<ChatMessage>): number;
  toolOverhead(): ToolOverhead;
  toolsTokens(tools: Iterable<ToolDefinition>): number;
  /** Prioritizes up to keepLeading messages. Check keptLeading and dropEnd before applying. */
  fitMessages(messages: Iterable<ChatMessage>, maxTokens: number, keepLeading?: number): FitPlan;
}
export declare class Stream {
  constructor(model?: string);
  static forModel(model: string): Stream;
  static resume(prefix: string | Uint8Array, knownTokens: number, model?: string, options?: EstimatorOptions | null): Stream;
  static resumeForModel(prefix: string | Uint8Array, knownTokens: number, model: string): Stream;
  readonly family: string;
  readonly pendingBytes: number;
  copy(): Stream;
  push(chunk: string | Uint8Array): number;
  pushBytes(chunk: Uint8Array): number;
  finish(): number;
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
export declare class MediaEstimator {
  constructor(model: string);
  readonly profile: string;
  image(width: number, height: number, detail?: Detail): MediaCounts;
  audio(frames: number, rate: number): MediaCounts;
  video(width: number, height: number, millis: number, detail?: Detail, soundtrack?: boolean): MediaCounts;
}
export declare function estimate(text: string | Uint8Array, model?: string, mode?: Mode, options?: EstimatorOptions | null): Estimate;
export declare function tokens(text: string | Uint8Array, model?: string, mode?: Mode, options?: EstimatorOptions | null): number;
export declare function tokensBatch(texts: Iterable<string | Uint8Array>, model?: string, mode?: Mode, options?: EstimatorOptions | null): number[];
export declare function tokensRange(text: string | Uint8Array, mode?: Mode): TokenRange;
export declare function tokensRangeBatch(texts: Iterable<string | Uint8Array>, mode?: Mode): TokenRange[];
export declare function estimateV1(text: string | Uint8Array, model?: string, mode?: V1Mode): Estimate;
export declare function families(): string[];
