// The browser verification lane runs this module on a private copy of the site.
const byId = id => document.getElementById(id);
const result = document.createElement("output");
result.id = "result";
document.body.append(result);
function check(condition, message) {
  if (!condition) throw new Error(message);
}
function select(id, value) {
  const control = byId(id);
  control.value = value;
  check(control.value === value, "missing option " + value);
  control.dispatchEvent(new Event("change"));
}
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

try {
  for (let i = 0; i < 100 && !byId("wasm-status").classList.contains("status-ready"); i++) {
    await delay(50);
  }
  check(byId("wasm-status").classList.contains("status-ready"), byId("wasm-status").textContent);
  const catalog = byId("cat-tbody");
  for (let i = 0; i < 100 && !catalog.children.length; i++) await delay(30);
  const filter = name => document.querySelector(`[data-filter="${name}"]`).click();
  filter("embedding");
  check(catalog.textContent.includes("embed-v5.0-pro") && catalog.textContent.includes("voyage-multimodal-3.5"), "embedding catalog");
  check(!catalog.textContent.includes("qwen4-max"), "generation model in embedding filter");
  filter("video");
  check(catalog.textContent.includes("gemini-embedding-2") && catalog.textContent.includes("VID"), "video catalog");
  check(!catalog.textContent.includes("embed-v5.0-pro"), "image-only rule in video catalog");
  filter("all");
  const input = byId("pg-input");
  input.value = "hello world";
  for (const option of byId("pg-model").options) {
    select("pg-model", option.value);
    check(Number(byId("m-tokens").textContent) > 0, "no count for " + option.value);
    const quality = option.value.startsWith("claude-") ? "estimate" : "exact";
    check(byId("m-quality").textContent === quality, "quality for " + option.value);
  }
  select("pg-model", "gpt-4o");
  check(byId("m-tokens").textContent === "2", "ordinary text");
  check(document.documentElement.scrollWidth <= innerWidth, "mobile overflow");

  input.value = "<|endoftext|>";
  select("pg-special", "allow_all");
  check(byId("m-tokens").textContent === "1", "allowed special token");
  check(!byId("cmp-note").hidden, "missing comparison mode disclosure");
  select("pg-special", "default");
  check(byId("cmp-note").hidden && Number(byId("m-tokens").textContent) > 1, "default token handling");

  input.value = " a".repeat(135000);
  select("pg-model", "gpt-4o");
  check(byId("m-context").classList.contains("context-overflow"), "overflow indicator");
  const rows = byId("cmp-tbody");
  rows.querySelector("button").click();
  await delay(100);
  check(rows.children.length > 1, "manual comparison");
  select("cmp-output", "2000");
  check(rows.querySelector("button"), "stale comparison after budget change");
  result.textContent = "passed";
} catch (error) {
  result.textContent = String(error);
}
