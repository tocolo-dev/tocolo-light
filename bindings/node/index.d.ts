/// <reference lib="esnext.disposable" />
export type AudioDirection = 'input' | 'output';
export type Detail = 'auto' | 'low' | 'medium' | 'high' | 'original';
export type Quality = 'exact' | 'formula' | 'estimate';
export type CountUnit = 'tokens' | 'audio_tokens' | 'encoder_positions' | 'codec_frames' | 'placeholders';
export interface Calibration {model:string;method:string;observed_tokens:number;proxy_tokens:number}
export interface Count { tokens: number; quality: Quality; unit: CountUnit; method: string }
export interface PdfCount { tokens: number; quality: 'estimate' | 'formula'; pages: number; extracted_text: Count | null; visual_allowance: number; scanned_warning?: boolean }
export interface ModelLimits { context_window?: number | null; max_input_tokens?: number | null; max_output_tokens?: number | null }
export type Limits = ModelLimits;
export interface ContextCheck { fits: boolean | null; remaining_context: number | null; context_overflow: number | null; input_overflow: number; output_overflow: number }
export interface ContextTier {
  threshold: number;
  input?: number | null;
  output?: number | null;
  cache_read?: number | null;
  cache_write?: number | null;
  reasoning?: number | null;
}
export interface Rates {
  input?: number | null;
  output?: number | null;
  cache_read?: number | null;
  cache_write?: number | null;
  input_audio?: number | null;
  output_audio?: number | null;
  reasoning?: number | null;
  batch_input?: number | null;
  batch_output?: number | null;
  batch_discount_bps?: number | null;
  long_context_threshold?: number | null;
  long_input?: number | null;
  long_output?: number | null;
  long_cache_read?: number | null;
  long_cache_write?: number | null;
  long_reasoning?: number | null;
  tiers?: ContextTier[];
}
export interface Usage {
  input?: number;
  output?: number;
  cache_read?: number;
  cache_write?: number;
  input_audio?: number;
  output_audio?: number;
  reasoning?: number;
  batch?: boolean;
}
export interface PriceSheet { source: string; models: Record<string, Rates> }
export type PricingTier = 'standard' | 'batch' | 'long_context' | 'batch_long_context';
export interface ExchangeRate { numerator: number; denominator: number; source: string }
export type CurrencyPricing =
  | { kind: "local"; currency: string; prices: PriceSheet }
  | { kind: "convert_usd"; currency: string; rate: ExchangeRate; prices?: PriceSheet | null };
export interface CurrencyCost {
  currency: string;
  source: string;
  tier: PricingTier;
  exchange_rate?: ExchangeRate;
  trillionths: Record<string, string>;
  total_trillionths: string;
  total: string;
}
export interface CostEstimate { source: string; tier: PricingTier; total_usd: string; total_trillionths_usd: string; trillionths_usd: Record<string,string> }
export interface CountBreakdown { text: number; framing: number; tools: number; response_format: number; images: number; audio: number; pdf: number; video: number }
export type TrimStrategy = 'drop_oldest' | 'keep_first_and_last';
export interface TrimOptions { maxTokens: number; reservedOutput?: number; strategy?: TrimStrategy; preserveToolPairs?: boolean; truncateLast?: boolean }
export interface TrimResult { request: Record<string, unknown>; count: RequestCount; dropped_messages: number; truncated_last: boolean }
export interface RequestCount { total: number; quality: Quality; method: string; breakdown: CountBreakdown; cached_input_tokens?: number; warnings?: string[] }
export interface BatchPlanner { max_tokens: number; max_items: number; overhead_tokens?: number }
export type Planner = BatchPlanner;
export type BatchOrder = 'input' | 'first_fit_decreasing';
export type Order = BatchOrder;
export type ChunkBoundary = 'token' | 'line' | 'paragraph' | 'sentence';
export interface Chunk { text: string; start_byte: number; end_byte: number; tokens: number }
export type TokenizerFormat = 'hf_json' | 'tokenizer.json' | 'tiktoken' | 'tekken' | 'sentencepiece';
export interface Batch { items: number[]; tokens: number; cost_trillionths_usd?: string }
export interface BilledBatch extends Batch { cost_trillionths_usd: string }
export interface StreamStats { tokens: number; quality: Quality; unit: CountUnit; method: string; total_bytes: number; chunk_count: number }
export interface RawTextCapability {
  backend: string;
  quality_with_cache: Quality;
  quality_without_cache: Quality;
  unit: CountUnit;
  artifact?: string | null;
  artifact_sha256?: string | null;
  artifact_revision?: string | null;
}
export interface VisionCapability {
  rule: string;
  unit: CountUnit;
  reference_source: string;
  processor_revision: string;
}
export interface AudioDirectionCapability {
  rule: string;
  unit: CountUnit;
  /** Hz required by this counting formula. Omitted when rate independent. */
  required_sample_rate?: number;
}
export interface AudioCapability {
  input?: AudioDirectionCapability | null;
  output?: AudioDirectionCapability | null;
}
export type VideoRule =
  | 'astra_read' | 'nova_lite_pro' | 'nova2_lite' | 'gemini_embedding' | 'gemini_resolution'
  | 'qwen_hosted' | 'qwen_vl_embedding' | 'voyage_multimodal' | 'minimax_m3'
  | 'nemotron_omni' | 'nemotron_nano_vl_v2';
export interface ModelCapabilities {
  raw_text: RawTextCapability;
  single_user_template: boolean;
  rerank_pair: boolean;
  vision?: VisionCapability | null;
  video?: VideoRule | null;
  audio?: AudioCapability | null;
  pdf?: string | null;
  bundled_pricing: boolean;
  has_limits: boolean;
}
export interface Model { id: string; provider: string; task: string; backend: string; artifact: string | null; released: string | null; limits?: Limits; vision: string | null; video?: VideoRule | null; pdf: string | null; audio?: { input?: string | null; output?: string | null }; single_user?: boolean; capabilities?: ModelCapabilities }
export interface ModelInfo extends Model { capabilities: ModelCapabilities }
export interface ChatMessage { role: string; content?: string | Record<string, unknown>[] | null; refusal?: string | null; name?: string; reasoning_content?: string; reasoning?: string; tool_calls?: Record<string, unknown>[]; function_call?: Record<string, unknown>; tool_call_id?: string }
export interface ChatRequest { model?: string; messages: ChatMessage[]; tools?: Record<string, unknown>[]; functions?: Record<string, unknown>[]; response_format?: Record<string, unknown>; [key: string]: unknown }
export interface ArtifactInfo {
  url?: string | null;
  revision: string;
  sha256: string;
  bytes: number;
  license: string;
  format?: string | null;
  pattern?: string | null;
  chunking?: string | null;
  ordinary_vocab_size?: number | null;
  embedding_special_tokens?: number | null;
  user_template?: {
    style: string;
    fixed_tokens: number;
    sha256: string;
    delimiters?: [string, string];
    trim?: boolean;
    scalar_only?: boolean;
  } | null;
  speech_voices?: Record<string, number> | null;
}
export interface CompareOptions {
  cache?: string | null;
  exactText?: boolean;
  outputTokens?: number;
  cacheReadTokens?: number;
  batchPricing?: boolean;
  prices?: PriceSheet | null;
  onlyFitting?: boolean;
  sortByCost?: boolean;
  library?: string;
}
export interface ModelComparison {
  model: string;
  requested_model?: string;
  provider: string;
  tokens: number;
  output_tokens: number;
  quality: Quality;
  method: string;
  fits_context: boolean | null;
  remaining_context: number | null;
  context_window: number | null;
  estimated_cost_usd: string | null;
  cost_trillionths_usd: string | null;
}
export function models(options?: {library?:string}): Model[];
export function modelInfo(id:string, options?: {library?:string}): ModelInfo;
export function artifacts(options?: {library?:string}): Record<string, ArtifactInfo>;
export function compareText(models: Iterable<string>, text: string, options?: CompareOptions): ModelComparison[];
export function compareRequest(models: Iterable<string>, request: Record<string, unknown>, options?: CompareOptions): ModelComparison[];
export class CounterPool {
  constructor(cache:string,options?:{library?:string});
  open(model:string,options?:{exactText?:boolean}): Counter;
  len(): number;
  preload(models: Iterable<string>, options?: { exactText?: boolean }): void;
  evict(model: string): boolean;
  clear(): void;
  compareText(models: Iterable<string>, text: string, options?: Omit<CompareOptions, 'cache' | 'library'>): ModelComparison[];
  compareRequest(models: Iterable<string>, request: Record<string, unknown>, options?: Omit<CompareOptions, 'cache' | 'library'>): ModelComparison[];
  [Symbol.dispose]():void;
  close():void;
}
export interface SampleOptions {
  maxRelativeError?: number;
  windowBytes?: number;
  minStrata?: number;
  maxStrata?: number;
  maxSampleFraction?: number;
}
export interface SampleEstimate {
  tokens: number;
  lower_bound_95: number;
  upper_bound_95: number;
  quality: Quality;
  method: string;
  relative_error_95: number;
  sampled_bytes: number;
  total_bytes: number;
  strata: number;
  exact_fallback: boolean;
}
export interface SampledContextCheck {
  estimate: SampleEstimate;
  context: ContextCheck;
  provisional: boolean;
}
export interface SectionProfile {
  label: string;
  kind: 'system' | 'message' | 'tool' | 'response_format' | 'framing';
  index?: number;
  role?: 'system' | 'developer' | 'user' | 'assistant' | 'tool';
  tokens: number;
  share_pct: number;
  breakdown: CountBreakdown;
  estimated_usd?: string;
}
export interface RequestProfile {
  model: string;
  total: number;
  quality: Quality;
  method: string;
  breakdown: CountBreakdown;
  context: ContextCheck;
  estimated_cost?: CostEstimate;
  sections: SectionProfile[];
  top_contributors: SectionProfile[];
  warnings?: string[];
}
export interface StreamCounters {
  total_bytes: number;
  chunk_count: number;
}
export class StreamCounter {
  private constructor();
  push(delta: string): number;
  pushBytes(chunk: Uint8Array): number;
  feed(delta: string): void;
  feedBytes(chunk: Uint8Array): void;
  reset(): void;
  tokens(): number;
  counters(): StreamCounters;
  stats(): StreamStats;
  cost(prices?: PriceSheet | null): CostEstimate;
  costWithInput(inputTokens: number, prices?: PriceSheet | null): CostEstimate;
  finish(): Count;
  [Symbol.dispose](): void;
  close(): void;
}
export class Counter {
  static fromArtifactBytes(model: string, data: Uint8Array, options?: { exactText?: boolean; library?: string }): Counter;
  static fromTokenizerBytes(name: string, format: TokenizerFormat, data: Uint8Array, options?: { pattern?: string | null; library?: string }): Counter;
  static fromTokenizerFile(name: string, format: TokenizerFormat, path: string, options?: { pattern?: string | null; library?: string }): Counter;
  stream(): StreamCounter;
  textWithSpecial(text: string, special?: 'default' | 'ordinary_only' | 'allow_all'): Count;
  estimateSampled(text: string, options?: SampleOptions): SampleEstimate;
  estimateFileSampled(path: string, options?: SampleOptions): SampleEstimate;
  checkContextSampled(text: string, reservedOutput?: number, options?: SampleOptions & { limits?: Limits | null; provisional?: boolean }): SampledContextCheck;
  fits(text:string, budget:number): boolean;
  truncate(text:string, budget:number): string;
  chunks(text:string, budget:number): string[];
  chunkWith(text:string, options:{maxTokens:number; overlapTokens?:number; boundary?:ChunkBoundary}): Chunk[];
  count(request:{op:'fits'; text:string; budget:number}): boolean;
  count(request:{op:'chunks'; text:string; budget:number}): string[];
  count(request:{op:'chunk_with'; text:string; options:{max_tokens:number; overlap_tokens?:number; boundary?:ChunkBoundary}}): Chunk[];
  count(request:{op:'truncate'; text:string; budget:number}): string;
  count(request:{op:'token_spans'; text:string}): [number, number][];
  count(request:{op:'text_with_special'; text:string; special?:'default' | 'ordinary_only' | 'allow_all'}): Count;
  count(request:{op:'estimate_sampled'; text:string; options?:Record<string, unknown>}): SampleEstimate;
  count(request:{op:'estimate_file_sampled'; path:string; options?:Record<string, unknown>}): SampleEstimate;
  count(request:{op:'check_context_sampled'; text:string; reserved_output?:number; limits?:Limits | null; provisional?:boolean; options?:Record<string, unknown>}): SampledContextCheck;
  textBatch(texts: Iterable<string>): number[];
  anthropicMessages(request: Record<string,unknown>): Count;
  anthropicMessagesDetailed(request: Record<string,unknown>): RequestCount;
  count(request: {op:'anthropic_messages';request:Record<string,unknown>}): Count;
  count(request: {op:'anthropic_messages_detailed';request:Record<string,unknown>}): RequestCount;
  geminiRequest(request: Record<string,unknown>, options?: { cachedTokens?: number | null }): Count;
  geminiRequestDetailed(request: Record<string,unknown>, options?: { cachedTokens?: number | null }): RequestCount;
  count(request: {op:'gemini_request';request:Record<string,unknown>;cached_tokens?:number | null}): Count;
  count(request: {op:'gemini_request_detailed';request:Record<string,unknown>;cached_tokens?:number | null}): RequestCount;
  chat(request: Record<string,unknown>): Count;
  chatDetailed(request: Record<string,unknown>): RequestCount;
  count(request: {op:'chat_detailed';request:Record<string,unknown>}): RequestCount;
  openaiResponses(request: Record<string,unknown>, options?: { priorTokens?: number | null }): RequestCount;
  count(request: {op:'openai_responses';request:Record<string,unknown>;prior_tokens?:number | null}): RequestCount;
  countRequest(request: Record<string,unknown>): RequestCount;
  count(request: {op:'count_request';request:Record<string,unknown>}): RequestCount;
  profileRequest(request: Record<string,unknown>, prices?: PriceSheet | null): RequestProfile;
  count(request: {op:'profile_request';request:Record<string,unknown>;prices?:PriceSheet | null}): RequestProfile;
  countRequestsBatch(requests: Iterable<Record<string,unknown>>): RequestCount[];
  count(request: {op:'count_requests_batch';requests:Record<string,unknown>[]}): RequestCount[];
  tokenSpans(text: string): [number, number][];
  trimRequest(request: Record<string,unknown>, options: TrimOptions): TrimResult;
  count(request: {op:'trim_request';request:Record<string,unknown>;options:Record<string,unknown>}): TrimResult;
  trimRequestsBatch(requests: Iterable<Record<string,unknown>>, options: TrimOptions): TrimResult[];
  count(request: {op:'trim_requests_batch';requests:Record<string,unknown>[];options:Record<string,unknown>}): TrimResult[];
  checkContext(inputTokens: number, reservedOutput?: number, limits?: Limits | null): ContextCheck;
  currencyCost(usage: Usage, pricing: CurrencyPricing): CurrencyCost;
  count(request: {op:'currency_cost';usage:Usage;pricing:CurrencyPricing}): CurrencyCost;
  cost(usage: Usage, prices?: PriceSheet | null): CostEstimate;
  planBatch(tokens: Iterable<number>, planner: Planner, order?: Order): Batch[];
  planBatchWithCosts(tokens: Iterable<number>, costsTrillionths: Iterable<number | string | bigint>, maxCostTrillionths: number | string | bigint, planner: Planner, order?: Order): BilledBatch[];
  count(request: {op:'plan_batch_with_costs';tokens:number[];costs_trillionths:(number | string)[];max_cost_trillionths:number | string;planner:Planner;order?:Order}): BilledBatch[];
  imageFile(path:string, detail?: Detail): Count;
  imageBytes(data:Uint8Array, detail?: Detail): Count;
  wavBytes(data:Uint8Array, direction: AudioDirection): Count;
  pdfBytes(data:Uint8Array): PdfCount;
  count(request: {op:'chat';request:ChatRequest | Record<string, unknown>}): Count;
  count(request: {op:'cost';usage:Usage;prices?:PriceSheet | null}): CostEstimate;
  count(request: {op:'check_context';input_tokens:number;reserved_output?:number;limits?:Limits | null}): ContextCheck;
  count(request: {op:'plan_batch';tokens:number[];planner:Planner;order?:Order}): Batch[];
  constructor(model: string, options?: {library?: string; cache?: string | null; exactText?: boolean});
  /** Return the raw token count without constructing a metadata object. */
  textTokens(text: string): number;
  /** Reuse work across edits. Pass an empty string to clear the bounded document cache. */
  recount(text: string): Count;
  count(request: {op:'recount';text:string}): Count;
  text(text: string, calibration?: Calibration | null): Count;
  userMessage(text: string, calibration?: Calibration | null): Count;
  /** Count one complete reranking input before truncation or padding. */
  rerankPair(query: string, document: string): Count;
  count(request: {op:'rerank_pair';query:string;document:string}): Count;
  speechRequest(text: string, voice: string): Count;
  image(width: number, height: number, detail?: Detail): Count;
  audio(frames: number, sampleRate: number, direction: AudioDirection, options?: { allowResample?: boolean }): Count;
  audioBytes(data: Uint8Array, direction: AudioDirection, options?: { allowResample?: boolean }): Count;
  audioFile(path: string, direction: AudioDirection, options?: { allowResample?: boolean }): Count;
  video(durationMs: number, options?: { fps?: number | null; width?: number | null; height?: number | null; detail?: Detail }): Count;
  wavFile(path: string, direction: AudioDirection): Count;
  pdfFile(path: string): PdfCount;
  count(request: {op:'text';text:string;calibration?:Calibration | null} | {op:'user_message';text:string;calibration?:Calibration | null} | {op:'speech_request';text:string;voice:string} | {op:'audio';frames:number;sample_rate:number;direction:AudioDirection;allow_resample?:boolean} | {op:'audio_file';path:string;direction:AudioDirection;allow_resample?:boolean} | {op:'video';duration_ms:number;fps?:number | null;width?:number | null;height?:number | null;detail?:Detail} | {op:'wav_file';path:string;direction:AudioDirection} | {op:'image';width:number;height:number;detail?:Detail} | {op:'image_file';path:string;detail?:Detail}): Count;
  count(request: {op:'pdf_file';path:string}): PdfCount;
  [Symbol.dispose]():void;
  close(): void;
}
