export type Detail = 'auto' | 'high' | 'low' | 'original';
export interface Calibration {model:string;method:string;observed_tokens:number;proxy_tokens:number}
export interface Count { tokens: number; quality: 'exact' | 'formula' | 'estimate'; method: string }
export interface PdfCount { tokens: number; quality: 'estimate' | 'formula'; pages: number; extracted_text: Count | null; visual_allowance: number }
export class Counter {
  constructor(model: string, options?: {library?: string; cache?: string; exactText?: boolean});
  text(text: string, calibration?: Calibration): Count;
  image(width: number, height: number, detail?: Detail): Count;
  pdf(path: string): PdfCount;
  count(request: {op:'text';text:string;calibration?:Calibration} | {op:'image';width:number;height:number;detail?:Detail} | {op:'image_file';path:string;detail?:Detail}): Count;
  count(request: {op:'pdf_file';path:string}): PdfCount;
  close(): void;
}
