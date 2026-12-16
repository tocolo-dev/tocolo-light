export type Mode = "balanced" | "fast" | "full" | "tiny";
export interface Estimate {
  readonly tokens: number;
  readonly quality: "estimate";
  readonly method: "tocolo-light-v1";
  readonly family: string;
  readonly mode: Mode;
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
export declare function estimate(text: string | Uint8Array, model?: string, mode?: Mode): Estimate;
export declare function families(): string[];
