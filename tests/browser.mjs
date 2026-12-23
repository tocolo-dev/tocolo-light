// Exercise the npm module in a real, offline browser without an HTTP server.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

const modulePath = process.env.PLAYWRIGHT_CORE || "target/browser/node_modules/playwright-core/index.mjs";
const { chromium } = await import(pathToFileURL(resolve(modulePath)));
const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM});
try {
  const page = await browser.newPage({offline: true, serviceWorkers: "block"});
  const requests = [];
  page.on("request", request => {
    if (/^https?:/.test(request.url())) requests.push(request.url());
  });
  const source = readFileSync(process.argv[2], "utf8");
  const slimSource = readFileSync(process.argv[3], "utf8");
  const rows = readFileSync(new URL("./contract.tsv", import.meta.url), "utf8").trim().split(/\r?\n/);
  assert.ok(rows.length >= 64);
  const current = readFileSync(new URL("./contract-v3.tsv", import.meta.url), "utf8").trim().split(/\r?\n/);
  assert.equal(current.length, 100);
  const result = await page.evaluate(async ({source, slimSource, rows, current}) => {
    const url = URL.createObjectURL(new Blob([source], {type: "text/javascript"}));
    const { Estimator, Stream, Fragment, V1Estimator, families, estimate, tokens, estimateV1, tokensRange } = await import(url);
    URL.revokeObjectURL(url);
    if (families().length !== 26) throw new Error("Missing profile");
    const v3u = estimate("hello world from browser v3!");
    if (v3u.family !== "universal" || v3u.method !== "tocolo-light-v3" || v3u.tokens !== tokens("hello world from browser v3!")) {
      throw new Error("Browser unified universal failed");
    }
    const v3o = new Estimator("gpt-4o", "full");
    const universal = new Estimator();
    const slimUrl = URL.createObjectURL(new Blob([slimSource], {type: "text/javascript"}));
    // A page's unrelated Buffer global must not select the Node loader.
    globalThis.Buffer = class Buffer {};
    const slim = await import(slimUrl);
    URL.revokeObjectURL(slimUrl);
    const edge = new slim.Estimator();
    delete globalThis.Buffer;
    const frame = document.body.appendChild(document.createElement("iframe"));
    const foreign = new frame.contentWindow.TextEncoder().encode("other frame 🚀");
    for (const counter of [universal, edge]) {
      if (counter.tokens(foreign) !== counter.tokens("other frame 🚀"))
        throw new Error("Cross-frame byte count mismatch");
    }
    frame.remove();
    if (slim.tokensRange || slim.V1Estimator || slim.families().join(",") !== "universal")
      throw new Error("Unexpected slim browser API");
    for (const value of ["", "hello world", "你好👋", "a\0b", "event: 💾\n".repeat(24000)]) {
      if (edge.tokens(value) !== universal.tokens(value)) throw new Error("Slim browser parity");
      const bytes = new TextEncoder().encode(value);
      const stream = new slim.Stream();
      stream.pushBytes(bytes.subarray(0, 1));
      stream.pushBytes(bytes.subarray(1));
      stream.finish();
      if (stream.tokens() !== new Estimator("universal", "full").tokens(value))
        throw new Error("Slim streaming failure");
    }
    for (const text of ["\uFEFFhello hello world hello", "one\uFEFFtwo", "你好\uFEFF🙂", "\uFEFF"]) {
      for (const budget of [1, 2, 3, 5, 17]) {
        const pieces = [...universal.chunks(text, budget)];
        if ([...edge.chunks(text, budget)].join("") !== text) throw new Error("Slim chunk loss");
        if (pieces.join("") !== text) throw new Error("Chunking discarded text");
        const prefix = universal.truncate(text, budget);
        if (!text.startsWith(prefix) ||
            new TextEncoder().encode(prefix).length !== universal.prefixWithinTokens(text, budget)) {
          throw new Error("Truncation changed the prefix");
        }
      }
    }
    const st = v3o.resume("hello ", v3o.tokens("hello "));
    if (Math.abs(st.push("world") - v3o.tokens("hello world")) > 1) throw new Error("Browser unified resume failed");
    const f = new Fragment("hello ", "gpt-4o").join(new Fragment("world", "gpt-4o"));
    if (f.tokens() !== v3o.tokens("hello world") || f.averagedTokens() < 2) throw new Error("Browser unified fragment failed");
    const decoder = new TextDecoder("utf-8", {fatal: true, ignoreBOM: true});
    for (const line of current) {
      const [model, mode, hex, repeat, family, ...values] = line.split("\t");
      const [count, scored, total, full, low, median, high, limit, cut, chat] = values.map(Number);
      const bytes = Uint8Array.from(hex.match(/../g) ?? [], pair => Number.parseInt(pair, 16));
      const text = decoder.decode(bytes).repeat(+repeat);
      const est = new Estimator(model, mode);
      const info = est.estimate(text);
      const range = tokensRange(text, mode);
      if (info.tokens !== count || info.family !== family || info.mode !== mode ||
          info.sampledBytes !== scored || info.totalBytes !== total ||
          est.tokensBatch([text])[0] !== count || est.stream().push(text) !== full ||
          range.low !== low || range.median !== median || range.high !== high ||
          est.prefixWithinTokens(text, limit) !== cut ||
          est.chatTokens([{role:"user", content:text}]) !== chat) throw new Error(line);
      if (model === "universal" && new slim.Estimator(model, mode).tokens(text) !== count)
        throw new Error("Slim discrepancy: " + line);
    }
    for (const line of rows) {
      const [model, mode, hex, repeat, family, tokens, sampled, total] = line.split("\t");
      const bytes = Uint8Array.from(hex.match(/../g) ?? [], pair => Number.parseInt(pair, 16));
      const text = decoder.decode(bytes).repeat(+repeat);
      const counter = new V1Estimator(model, mode);
      for (const input of [text, new TextEncoder().encode(text)]) {
        const v = counter.estimate(input);
        if (v.family !== family || v.mode !== mode || v.tokens !== +tokens ||
            counter.tokens(input) !== +tokens || v.quality !== "estimate" ||
            v.method !== "tocolo-light-v1" || v.sampledBytes !== +sampled ||
            v.totalBytes !== +total || v.sampled !== (+sampled < +total)) {
          throw new Error(line);
        }
      }
    }
    for (const invalid of ["\ud800", new Uint8Array([255])]) {
      let rejected = false;
      try { estimate(invalid); } catch (err) { rejected = err instanceof TypeError; }
      if (!rejected) throw new Error("Invalid UTF input accepted");
    }
    if (estimateV1("123".repeat(100000)).tokens !== 100000)
      throw new Error("Memory growth failure");
    return estimateV1("hello world").tokens;
  }, {source, slimSource, rows, current});
  assert.equal(result, 2);
  const failures = [];
  page.on("pageerror", err => failures.push(err.message));
  page.setDefaultTimeout(5000);
  const demo = new URL("../dist/tocolo-light.html", import.meta.url).href;
  await page.setViewportSize({width: 1340, height: 860});
  await page.goto(demo);
  await page.waitForFunction(() => document.querySelector("#estimate").textContent !== "—");
  const initialEst = Number(
    (await page.locator("#estimate").textContent()).replace(/,/g, "")
  );
  assert.ok(initialEst >= 100 && initialEst <= 120, `unexpected prompt estimate ${initialEst}`);
  assert.equal(await page.locator("#family option").count(), 27);
  assert.equal(await page.locator("#ref").textContent(), "110");
  assert.equal(await page.locator("#rule").textContent(), "95");
  await page.screenshot({path:"target/check/playground-desktop.png", fullPage:true});
  await page.getByRole("button", {name:"JSON"}).click();
  assert.equal(await page.locator("#ref").textContent(), "167");
  await page.getByRole("button", {name:"Long log"}).click();
  await page.locator("#modeSummary").click();
  await page.getByRole("button", {name:"Tiny"}).click();
  assert.equal(await page.locator("#coverage").textContent(), "512 of 9,259 bytes scored");
  await page.getByRole("button", {name:"Selective"}).click();
  assert.equal(await page.locator("#coverage").textContent(), "4,096 of 9,259 bytes scored");
  await page.getByRole("button", {name:"Full", exact:true}).click();
  assert.equal(await page.locator("#coverage").textContent(), "9,259 of 9,259 bytes scored");
  await page.locator("#modeSummary").click();
  await page.selectOption("#family","universal");
  await page.locator("#referenceRow").waitFor({state:"hidden"});
  await page.selectOption("#family","claude-modern");
  await page.locator("#referenceRow").waitFor({state:"hidden"});
  await page.selectOption("#family","qwen3");
  await page.getByRole("button", {name:"Languages"}).click();
  await page.locator("#referenceRow").waitFor({state:"visible"});
  await page.setViewportSize({width: 390, height: 844});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  await page.screenshot({path:"target/check/playground-mobile.png",fullPage:true});
  await page.locator("#input").fill("123456789");
  await page.locator("#referenceRow").waitFor({state:"hidden"});
  assert.equal(await page.locator("#estimate").textContent(), "9");
  await page.getByRole("tab", {name:"Compare Models"}).click();
  assert.equal(await page.locator("#compareList .cmp-row").count(), 12);
  const names = await page.locator("#compareList .cmp-name").allTextContents();
  assert.deepEqual(names.slice(0, 11), [
    "universal", "o200k", "claude-modern", "gemini4", "gemma4", "llama4", "qwen4",
    "deepseek", "kimi", "grok", "mistral-large",
  ]);
  await page.getByRole("tab", {name:"Estimate & Truncate"}).click();
  await page.getByRole("button", {name:"JSON"}).click();
  await page.getByRole("tab", {name:"Chunking Lab"}).click();
  assert.ok(await page.locator("#chunkList .chunk-card").count() >= 2);
  assert.ok(await page.locator("#chunkList .ov-mark").count() >= 1);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  // Qwen3 Full counts these digits one-for-one. Repeated text matches the
  // entire preceding piece, but only eight source positions overlap.
  await page.getByRole("tab", {name:"Estimate & Truncate"}).click();
  await page.selectOption("#family", "qwen3");
  await page.locator("#input").fill("7".repeat(640));
  await page.getByRole("tab", {name:"Chunking Lab"}).click();
  assert.equal(await page.locator("#chunkList .ov-mark").first().textContent(), "7".repeat(8));
  await page.getByRole("tab", {name:"Estimate & Truncate"}).click();
  await page.locator("#input").fill("7".repeat(200000));
  await page.getByRole("tab", {name:"Chunking Lab"}).click();
  assert.equal(await page.locator("#chunkList .chunk-card").count(), 48);
  assert.match(await page.locator("#chunkSummary").textContent(), /First 4,096 chunks/);
  assert.match(await page.locator("#chunkList .sub-note").textContent(), /only the first/);
  await page.getByRole("tab", {name:"Chat Messages"}).click();
  assert.ok(Number((await page.locator("#chatTotal").textContent()).replace(/,/g, "")) > 20);
  // Delete all chat messages -> must cleanly display 0 tokens without crashing
  while (await page.locator("#chatList button").count() > 0) {
    await page.locator("#chatList button").first().click();
  }
  assert.equal(await page.locator("#chatTotal").textContent(), "0");
  await page.getByRole("tab", {name:"Media Calculator"}).click();
  assert.ok(Number((await page.locator("#mediaTotal").textContent()).replace(/,/g, "")) > 0);
  // Wave 27: huge audio duration + sample rate must clamp safely without crashing
  await page.locator('#mediaKind button[data-kind="audio"]').click();
  await page.locator("#audSec").fill("999999999");
  await page.locator("#audRate").fill("999999999");
  assert.ok((await page.locator("#mediaTotal").textContent()).length > 0);
  // Adversarial XSS payload, lone surrogate & emoji overlap in Estimate + Chunking Lab
  await page.getByRole("tab", {name:"Estimate & Truncate"}).click();
  await page.locator("#input").evaluate(el => { el.value = "surrogate \uD800 test"; el.dispatchEvent(new Event("input")); });
  await page.waitForTimeout(50);
  assert.ok(Number((await page.locator("#estimate").textContent()).replace(/,/g, "")) > 0);
  await page.locator("#input").fill('<img src=x onerror="window.__xss=1"><script>window.__xss=2</script> ' + "🚀😀🎉 中文 ".repeat(30));
  await page.getByRole("tab", {name:"Chunking Lab"}).click();
  assert.ok(await page.locator("#chunkList .chunk-card").count() >= 2);
  assert.equal(await page.evaluate(() => window.__xss), undefined);
  await page.getByRole("tab", {name:"Estimate & Truncate"}).click();
  await page.getByRole("button", {name:"Clear"}).click();
  assert.equal(await page.locator("#estimate").textContent(), "0");
  await page.goto(new URL("../site/index.html", import.meta.url).href);
  await page.setViewportSize({width: 1340, height: 860});
  assert.equal(await page.locator("#langTabs button").count(), 10);
  for (const tab of await page.locator("#langTabs button").all()) {
    await tab.click();
    assert.equal(await tab.getAttribute("aria-selected"), "true");
    const code = await page.locator("#codeBlock").textContent();
    assert.ok(code.trim());
    // Check rendered code, since the site's JS template strings consume escapes.
    switch (await tab.textContent()) {
      case "Python":
        assert.ok(code.includes('prefix = "You are helpful.\\n"'));
        assert.ok(code.includes("known_tokens=est.prepare(prefix).tokens()"));
        break;
      case "Swift":
        assert.ok(code.includes('let systemText = "System prompt.\\n"'));
        assert.ok(code.includes("try est.prepare(systemText).tokens()"));
        break;
      case "Go":
        assert.ok(code.includes("if err != nil"));
        assert.ok(code.includes("return est.ChatTokens("));
        break;
    }
  }
  await page.locator("#themeToggle").click();
  await page.setViewportSize({width: 390, height: 844});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
  assert.deepEqual(failures, []);
  assert.deepEqual(requests, []);
  console.log("Chromium", browser.version(), "OK ·", rows.length, "v1 and", current.length,
    "v3 vectors + playground + 10-language site, offline");
} finally {
  await browser.close();
}
