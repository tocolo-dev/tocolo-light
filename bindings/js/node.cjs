// CommonJS entry point for Node: reuses the single embedded WASM payload in index.js.
"use strict";
const { readFileSync } = require("node:fs");
const { join } = require("node:path");

function moduleBytes() {
  const src = readFileSync(join(__dirname, "index.js"), "utf8");
  const marker = '/*TOCOLO_WASM_B64*/"';
  const start = src.indexOf(marker);
  const end = start < 0 ? -1 : src.indexOf('"/*/TOCOLO_WASM_B64*/', start + marker.length);
  if (start < 0 || end < 0) throw new Error("Embedded Tocolo Light WASM payload not found");
  return Buffer.from(src.slice(start + marker.length, end), "base64");
}
