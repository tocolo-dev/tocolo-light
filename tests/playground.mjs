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
  filter("reranking");
  showAllMatches();
  check(catalog.textContent.includes("nlpai-lab/KURE-Reranker-base") &&
    !catalog.textContent.includes("nlpai-lab/KURE-v3"), "reranker catalog");
  filter("korean");
  showAllMatches();
  check(catalog.textContent.includes("skt/A.X-K2") && catalog.textContent.includes("solar-pro-4") &&
    !catalog.textContent.includes("gpt-4o"), "Korean study catalog");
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

  const search = term => {
    byId("cat-search").value = term;
    filter("all"); // Render immediately, without a debounce timer.
    return [...catalog.querySelectorAll(".model-id-cell")].map(cell => cell.textContent);
  };
  for (const [term, expected] of [
    ["openrouter/anthropic/claude-sonnet-4.6", "claude-sonnet-4-6"],
    ["openrouter/openai/gpt-4o", "gpt-4o"],
    ["openrouter/gpt-4o", "gpt-4o"],
    ["amazon-bedrock/amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0"],
    ["moonshotai/kimi-k3", "moonshotai/Kimi-K3"],
    ["moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro"],
    ["google/gemma-4-26b-a4b-it", "google/gemma-4-26B-A4B-it"],
    ["mongodb/voyage-4", "voyage-4"],
    ["OPENROUTER/MONGODB/VOYAGE-4", "voyage-4"],
    ["deepseek/deepseek-v4-flash", "deepseek-v4-flash"],
    ["openrouter/deepseek/deepseek-v4-flash", "deepseek-ai/DeepSeek-V4-Flash"],
    ["openrouter/qwen/qwen3.8-max-0902", "qwen3.8-max"],
  ]) {
    const ids = search(term);
    check(ids.length === 1 && ids[0] === expected, "wrong catalog target for " + term);
  }
  for (const variant of [":free", ":batch", "-2099-01-01"]) {
    check(!search("openrouter/openai/gpt-4o" + variant).length, "substituted route " + variant);
  }
  check(search("3.8").length > 1, "numeric model search");
  for (const query of ["Korean", "한국어", "한국어".normalize("NFD")]) {
    search(query);
    filter("embedding");
    check(catalog.textContent.includes("nlpai-lab/KURE-v3") &&
      !catalog.textContent.includes("text-embedding-3-small"), "Korean embedding search");
  }
  byId("cat-reset").click();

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
  select("pg-model", "text-embedding-3-small");
  check(Number(byId("m-cost").textContent.slice(1)) > 0, "embedding input price rounded to zero");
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

  // tiktoken o200k_base ordinary counts. Search accepts both forms, but
  // the editor must preserve the user's bytes even when they look identical.
  for (const [form, bytes, tokens] of [["NFC", 44, 17], ["NFD", 101, 101]]) {
    input.value = "값이 꽤 올랐잖아요. 괜찮으세요?".normalize(form);
    select("pg-model", "gpt-4o");
    check(byId("input-meta").textContent.includes(bytes + " UTF-8 bytes") &&
      byId("m-tokens").textContent === String(tokens), "Hangul " + form);
  }

  input.value = "<|endoftext|>";
  select("pg-special", "allow_all");
  check(byId("m-tokens").textContent === "1", "allowed special token");
  check(!byId("cmp-note").hidden, "missing comparison mode disclosure");
  select("pg-special", "default");
  check(byId("cmp-note").hidden && Number(byId("m-tokens").textContent) > 1, "default token handling");

  // GPT-5 permits 272,000 input tokens in a 400,000-token combined window.
  // Show the binding cap and the larger overage even when both are exceeded.
  for (const [length, excess] of [[272001, "1"], [400001, "128,001"]]) {
    input.value = " a".repeat(length);
    select("pg-model", "gpt-5");
    const budget = byId("m-context").textContent;
    check(budget.includes(`of 272,000 (+${excess} over)`), "wrong input limit: " + budget);
  }

  input.value = " a".repeat(135000);
  select("pg-model", "gpt-4o");
  check(byId("m-context").classList.contains("context-overflow"), "overflow indicator");
  const rows = byId("cmp-tbody");
  const updated = new Promise(resolve => {
    const observer = new MutationObserver(() => {
      if (rows.children.length > 1) {
        observer.disconnect();
        resolve();
      }
    });
    observer.observe(rows, { childList: true });
  });
  rows.querySelector("button").click();
  await updated;
  check(rows.children.length > 1, "manual comparison");
  select("cmp-output", "2000");
  check(rows.querySelector("button"), "stale comparison after budget change");
  result.textContent = "passed";
} catch (error) {
  result.textContent = String(error);
}
