export type AudioDirection = 'input' | 'output';
export type Detail = 'auto' | 'high' | 'low' | 'original';
export interface Calibration {model:string;method:string;observed_tokens:number;proxy_tokens:number}
export interface Count { tokens: number; quality: 'exact' | 'formula' | 'estimate'; method: string }
export interface PdfCount { tokens: number; quality: 'estimate' | 'formula'; pages: number; extracted_text: Count | null; visual_allowance: number }
export class Counter {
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
  close(): void;
}
