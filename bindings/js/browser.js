// Browser build. The package embeds its own Wasm. No fetch or filesystem.
function moduleBytes() {
  const blob = "__TOCOLO_LIGHT_WASM__";
  if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(blob);
  const raw = atob(blob);
  const binary = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; ++i) binary[i] = raw.charCodeAt(i);
  return binary;
}
