// Shared standalone module loader (browsers, Node ESM, Bun, Deno, edge).
function moduleBytes() {
  const blob = /*TOCOLO_WASM_B64*/"__TOCOLO_LIGHT_WASM__"/*/TOCOLO_WASM_B64*/;
  if (typeof Buffer === "function") return Buffer.from(blob, "base64");
  if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(blob);
  const raw = atob(blob);
  const binary = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; ++i) binary[i] = raw.charCodeAt(i);
  return binary;
}
