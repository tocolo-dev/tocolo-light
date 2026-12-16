// Node uses a separate, local Wasm file for faster first use.
import { readFileSync } from "node:fs";

function moduleBytes() {
  return readFileSync(new URL("./core.wasm", import.meta.url));
}
