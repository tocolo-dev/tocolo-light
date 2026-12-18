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
export declare class V3Estimator {
  constructor(model?: string, mode?: V3Mode);
  readonly family: string;
  readonly mode: V3Mode;
  tokens(text: string | Uint8Array): number;
  estimate(text: string | Uint8Array): Estimate;
}
export declare function estimate(text: string | Uint8Array, model?: string, mode?: Mode): Estimate;
export declare function estimateV3(text: string | Uint8Array, model?: string, mode?: V3Mode): Estimate;
export declare function families(): string[];
