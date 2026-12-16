// CommonJS entry point for Node.
"use strict";
const { readFileSync } = require("node:fs");
const { join } = require("node:path");

function moduleBytes() {
  return readFileSync(join(__dirname, "core.wasm"));
}
