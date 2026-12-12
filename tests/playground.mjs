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

try {
  // Await the actual loader, including async decompression in the Pages build.
  const app = await import(document.querySelector('script[type="module"][src]').src);
  await app.ready;
  check(byId("wasm-status").classList.contains("status-ready"), byId("wasm-status").textContent);
  const catalog = byId("cat-tbody");
  const filter = name => document.querySelector(`[data-filter="${name}"]`).click();
  const showAllMatches = () => {
    while (!byId("cat-more").classList.contains("hidden")) {
      const count = catalog.children.length;
      byId("cat-more").click();
      check(catalog.children.length > count, "pagination stalled");
    }
  };
  filter("embedding");
  showAllMatches();
  check(catalog.textContent.includes("embed-v5.0-pro") && catalog.textContent.includes("voyage-multimodal-3.5"), "embedding catalog");
  check(!catalog.textContent.includes("qwen4-max"), "generation model in embedding filter");
  filter("video");
  showAllMatches();
  check(catalog.textContent.includes("gemini-embedding-2") && catalog.textContent.includes("VID"), "video catalog");
  check(!catalog.textContent.includes("embed-v5.0-pro"), "image-only rule in video catalog");
  // Model discovery should use text fidelity rather than the presence of
  // a tokenizer file. Claude is bundled but its reconstruction is an estimate.
  filter("all");
  select("cat-method", "bundled");
  showAllMatches();
  check(catalog.textContent.includes("gpt-4o") && !catalog.textContent.includes("claude-opus"), "exact filter");
  select("cat-method", "artifact");
  check(catalog.textContent.includes("exact · install") && !catalog.querySelector("a"), "installed tokenizer filter");
  select("cat-method", "estimate");
  select("cat-provider", "anthropic");
  const opus = [...catalog.querySelectorAll("a")].find(a => a.textContent === "claude-opus-5-5");
  check(opus, "missing estimated counter link");
  opus.click();
  check(byId("pg-model").value === "claude-opus-5-5" && byId("m-quality").textContent === "estimate", "catalog selection");
  byId("cat-reset").click();
  check(!byId("cat-provider").value && !byId("cat-method").value, "catalog reset");

  for (const id of ["java", "kotlin", "dotnet", "python", "cli"]) {
    const tab = byId("tab-" + id);
    tab.click();
    check(tab.getAttribute("aria-selected") === "true" && byId("code-content").textContent.includes("hello world"), id + " example");
  }
  byId("tab-cli").dispatchEvent(new KeyboardEvent("keydown", {key: "ArrowRight"}));
  check(document.activeElement.id === "tab-rust", "keyboard tab selection");
  const initial = document.documentElement.dataset.theme;
  byId("theme-toggle").click();
  check(document.documentElement.dataset.theme !== initial, "theme switch");
  byId("theme-toggle").click();

  const input = byId("pg-input");
  byId("pg-clear").click();
  check(input.value === "" && byId("m-tokens").textContent === "0", "clear editor");
  input.value = "hello world";
  for (const option of byId("pg-model").options) {
    select("pg-model", option.value);
    check(Number(byId("m-tokens").textContent) > 0, "no count for " + option.value);
    const quality = option.value.startsWith("claude-") ? "estimate" : "exact";
    check(byId("m-quality").textContent === quality, "quality for " + option.value);
  }
  select("pg-model", "gpt-4o");
  check(byId("m-tokens").textContent === "2", "ordinary text");
  const repeated = " hello".repeat(3000);
  for (const [text, expected] of [[repeated, 3000], [repeated + " world", 3001], ["hello world", 2]]) {
    input.value = text;
    select("pg-model", "gpt-4o");
    check(byId("m-tokens").textContent.replace(/[^0-9]/g, "") === String(expected), "edited text");
  }
  check(document.documentElement.scrollWidth <= innerWidth, "mobile overflow");
  const [first, second] = byId("pg-spans").querySelectorAll(".tok");
  first.dispatchEvent(new KeyboardEvent("keydown", {key: "ArrowRight", bubbles: true}));
  check(document.activeElement === second && byId("spans-meta").textContent.includes("[5, 11)"), "span byte range");
  input.value = "<script>🙂</script>";
  select("pg-model", "gpt-4o");
  check(!byId("pg-spans").querySelector("script") && byId("input-meta").textContent.includes("21 UTF-8 bytes"), "literal markup and Unicode");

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
  // Chrome's dump-dom virtual clock can expire while a binary asset decodes.
  // Capture the scheduled work for this click and flush it deterministically.
  const tasks = [];
  const timer = window.setTimeout;
  try {
    window.setTimeout = callback => tasks.push(callback);
    rows.querySelector("button").click();
  } finally {
    window.setTimeout = timer;
  }
  check(tasks.length === 1, "manual comparison scheduled once");
  tasks[0]();
  check(rows.children.length > 1, "manual comparison");
  select("cmp-output", "2000");
  check(rows.querySelector("button"), "stale comparison after budget change");
  result.textContent = "passed";
} catch (error) {
  result.textContent = String(error);
}
