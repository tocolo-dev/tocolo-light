/// <reference lib="esnext.disposable" />
export type AudioDirection = 'input' | 'output';
export type Detail = 'auto' | 'high' | 'low' | 'original';
export interface Calibration {model:string;method:string;observed_tokens:number;proxy_tokens:number}
export interface Count { tokens: number; quality: 'exact' | 'formula' | 'estimate'; method: string }
export interface PdfCount { tokens: number; quality: 'estimate' | 'formula'; pages: number; extracted_text: Count | null; visual_allowance: number }
export interface Limits { context_window?: number | null; max_input_tokens?: number | null; max_output_tokens?: number | null }
export interface ContextCheck { fits: boolean | null; remaining_context: number | null; context_overflow: number | null; input_overflow: number; output_overflow: number }
export type Usage = Partial<Record<'input' | 'output' | 'cache_read' | 'cache_write' | 'input_audio' | 'output_audio' | 'reasoning', number>>;
export interface PriceSheet { source: string; models: Record<string, Usage> }
export interface CostEstimate { source: string; total_usd: string; total_trillionths_usd: string; trillionths_usd: Record<string,string> }
export interface Planner { max_tokens: number; max_items: number; overhead_tokens?: number }
export type Order = 'input' | 'first_fit_decreasing';
export interface Batch { items: number[]; tokens: number }
export interface Model { id: string; provider: string; task: string; backend: string; artifact: string | null; released: string | null; limits?: Limits; vision: string | null; pdf: string | null; audio?: { input?: string | null; output?: string | null }; single_user?: boolean }
export interface ChatMessage { role: string; content: string; name?: string; reasoning_content?: string }
export interface ChatRequest { model?: string; messages: ChatMessage[]; tools?: {type: 'function'; function: {name: string; description: string; parameters: {type:'object'; properties: Record<string,{type:string;description:string;enum?:string[]}>; required?:string[]}}}[] }
export function models(options?: {library?:string}): Model[];
export function modelInfo(id:string, options?: {library?:string}): Model;
export class CounterPool {
  constructor(cache:string,options?:{library?:string});
  open(model:string,options?:{exactText?:boolean}): Counter;
  [Symbol.dispose]():void;
  close():void;
}
export class Counter {
  truncate(text:string, budget:number): string;
  chunks(text:string, budget:number): string[];
  count(request:{op:"chunks"; text:string; budget:number}): string[];
  count(request:{op:"truncate"; text:string; budget:number}): string;
  textBatch(texts: Iterable<string>): number[];
  anthropicMessages(request: Record<string,unknown>): Count;
  count(request: {op:'anthropic_messages';request:Record<string,unknown>}): Count;
  geminiRequest(request: Record<string,unknown>): Count;
  count(request: {op:'gemini_request';request:Record<string,unknown>}): Count;
  chat(request: ChatRequest): Count;
  checkContext(inputTokens: number, reservedOutput?: number, limits?: Limits): ContextCheck;
  cost(usage: Usage, prices?: PriceSheet): CostEstimate;
  planBatch(tokens: number[], planner: Planner, order?: Order): Batch[];
  imageFile(path:string, detail?: Detail): Count;
  imageBytes(data:Uint8Array, detail?: Detail): Count;
  wavBytes(data:Uint8Array, direction: AudioDirection): Count;
  pdfBytes(data:Uint8Array): PdfCount;
  count(request: {op:'chat';request:ChatRequest}): Count;
  count(request: {op:'cost';usage:Usage;prices?:PriceSheet}): CostEstimate;
  count(request: {op:'check_context';input_tokens:number;reserved_output:number;limits?:Limits}): ContextCheck;
  count(request: {op:'plan_batch';tokens:number[];planner:Planner;order:Order}): Batch[];
  constructor(model: string, options?: {library?: string; cache?: string; exactText?: boolean});
  text(text: string, calibration?: Calibration): Count;
  userMessage(text: string, calibration?: Calibration): Count;
  speechRequest(text: string, voice: string): Count;
  image(width: number, height: number, detail?: Detail): Count;
  audio(frames: number, sampleRate: number, direction: AudioDirection): Count;
  wavFile(path: string, direction: AudioDirection): Count;
  pdf(path: string): PdfCount;
  count(request: {op:'text';text:string;calibration?:Calibration} | {op:'user_message';text:string;calibration?:Calibration} | {op:'speech_request';text:string;voice:string} | {op:'audio';frames:number;sample_rate:number;direction:AudioDirection} | {op:'wav_file';path:string;direction:AudioDirection} | {op:'image';width:number;height:number;detail?:Detail} | {op:'image_file';path:string;detail?:Detail}): Count;
  count(request: {op:'pdf_file';path:string}): PdfCount;
  [Symbol.dispose]():void;
  close(): void;
}
