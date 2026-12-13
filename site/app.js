const PRESETS = {
  prompt: document.getElementById("pg-input").defaultValue,
  code: `use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    println!("{}", counter.text("hello world")?.tokens);
    Ok(())
}`,
  json: JSON.stringify(
    {
      name: "lookup_docs",
      description: "Search offline API documentation with deterministic token budgets.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "Search keywords" },
          max_results: { type: "integer", description: "Upper bound on results" },
          languages: { type: "array", items: { type: "string" } },
        },
        required: ["query"],
      },
    },
    null,
    2,
  ),
  special: `Literal special-token handling:\n<|endoftext|> and <|endofprompt|> appear in user text.\nSelect gpt-4o and switch between default and allow all to compare counts.`,
};

const COMPARE_MODELS = [
  "gpt-4o",
  "gpt-4o-mini",
  "gpt-5",
  "claude-haiku-4-5-20251001",
  "claude-sonnet-4-6",
  "claude-opus-5-5",
];

const NATIVE_BUILD = "cargo build --locked --release --lib --features ffi,parallel";
const JVM_SETUP = `JDK 22+ · Add the JAR to your classpath and run with --enable-native-access=ALL-UNNAMED. For JDK 17/21 see the JNA build in bindings/jvm.
Pass the shared library path as the first argument.
${NATIVE_BUILD}
python3 bindings/jvm/build.py`;
const QUICKSTARTS = [
  {
    id: "cli",
    label: "CLI",
    caption: "Run in the repository root.",
    code: 'cargo run --release --locked --features cli -- -q text gpt-4o "hello world"',
  },
  {
    id: "rust",
    label: "Rust",
    caption: 'Check out Tocolo next to your project. Under [dependencies] in Cargo.toml, add\ntocolo = { path = "../tocolo" }',
    code: `use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    println!("{}", counter.text("hello world")?.tokens);
    Ok(())
}`,
  },
  {
    id: "python",
    label: "Python",
    caption: `From the repository root on macOS or Linux, use Rust and Python 3.11+ with pip. Run the example with the virtual environment's Python.
wheel=$(python3 scripts/package_native.py --only wheel)
python3 -m venv target/quickstart
target/quickstart/bin/python -m pip install --no-index "$wheel"`,
    code: `from tocolo import Counter

with Counter("gpt-4o", exact_text=True) as counter:
    print(counter.text_tokens("hello world"))
    assert counter.text_batch(["hello world", ""]) == [2, 0]`,
  },
  {
    id: "ts",
    label: "Node / TS",
    caption: `From the repository root, use Rust, Python 3.11+, Node 22+ and npm. Save the example as main.mjs in the new directory.
archive=$(python3 scripts/package_native.py --only node)
npm install --prefix target/node-example "$archive"
cd target/node-example`,
    code: `import { Counter } from "tocolo-native";

const counter = new Counter("gpt-4o", { exactText: true });
try {
  console.log(counter.text("hello world").tokens);
} finally {
  counter.close();
}`,
  },
  {
    id: "wasm",
    label: "WASM",
    caption: `Build from the repository root with wasm-bindgen matching Cargo.lock. Serve the output over HTTP.
rustup target add wasm32-unknown-unknown
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
wasm-bindgen target/wasm32-unknown-unknown/wasm-release/tocolo.wasm --target web --out-dir pkg`,
    code: `import init, { Counter } from "./pkg/tocolo.js";

await init();
const counter = new Counter("gpt-4o", true);
try {
  console.log(counter.textTokens("hello world")); // 2n
} finally {
  counter.free();
}`,
  },
  {
    id: "java",
    label: "Java",
    caption: JVM_SETUP,
    code: `import io.tocolo.Tocolo;
import java.nio.file.Path;

class Example {
    public static void main(String[] args) {
        var lib = Tocolo.load(Path.of(args[0]));
        try (var counter = lib.open("gpt-4o", true)) {
            System.out.println(counter.tokens("hello world"));
        }
    }
}`,
  },
  {
    id: "kotlin",
    label: "Kotlin",
    caption: JVM_SETUP,
    code: `import io.tocolo.Tocolo
import java.nio.file.Path

fun main(args: Array<String>) {
    val lib = Tocolo.load(Path.of(args.single()))
    lib.open("gpt-4o", true).use { counter ->
        println(counter.tokens("hello world"))
    }
}`,
  },
  {
    id: "dotnet",
    label: "C# / .NET",
    caption: `Pack with the .NET 10 SDK for .NET 10 or 11 apps. Set TOCOLO_LIBRARY to the absolute shared library path before running your app.
${NATIVE_BUILD}
dotnet pack bindings/dotnet/Tocolo/Tocolo.csproj -c Release --artifacts-path target/dotnet -o target/dotnet/feed
dotnet add MyApp/MyApp.csproj package Tocolo --source "$PWD/target/dotnet/feed"`,
    code: `using System;
using Tocolo;

using var counter = new Counter("gpt-4o", exactText: true);
Console.WriteLine(counter.TextTokens("hello world"));`,
  },
  {
    id: "cpp",
    label: "C++17",
    caption: `${NATIVE_BUILD}
c++ -std=c++17 -Ibindings/include -Ibindings/cpp example.cpp -Ltarget/release -ltocolo -Wl,-rpath,"$PWD/target/release"`,
    code: `#include "tocolo.hpp"
#include <iostream>

int main() {
    auto counter = tocolo::Counter::open("gpt-4o", nullptr, true);
    std::cout << counter.text_tokens("hello world") << "\\n";
}`,
  },
  {
    id: "swift",
    label: "Swift",
    caption: `Add the SwiftPM package at bindings/swift and link against libtocolo in target/release.
${NATIVE_BUILD}`,
    code: `import Tocolo

let counter = try Counter(model: "gpt-4o", exactText: true)
print(try counter.textTokens("hello world"))`,
  },
  {
    id: "go",
    label: "Go",
    caption: `Use the local cgo module at bindings/go with a replace directive in your go.mod.
${NATIVE_BUILD}
export CGO_LDFLAGS="-L$PWD/target/release -Wl,-rpath,$PWD/target/release"`,
    code: `package main

import (
    "fmt"
    tocolo "example.com/tocolo/bindings/go/v2"
)

func main() {
    c, err := tocolo.Open("gpt-4o", "", true)
    if err != nil { panic(err) }
    defer c.Close()
    n, err := c.TextTokens("hello world")
    if err != nil { panic(err) }
    fmt.Println(n)
}`,
  },
  {
    id: "ruby",
    label: "Ruby",
    caption: `Install the fiddle gem. Set TOCOLO_LIBRARY to the absolute shared library path.
${NATIVE_BUILD}
ruby -Ibindings/ruby/lib example.rb`,
    code: `require "tocolo"

Tocolo::Counter.open("gpt-4o", exact_text: true) do |counter|
  puts counter.text("hello world")["tokens"]
end`,
  },
  {
    id: "c",
    label: "C",
    caption: `${NATIVE_BUILD}
cc -std=c11 -Ibindings/include example.c -Ltarget/release -ltocolo -Wl,-rpath,"$PWD/target/release"`,
    code: `#include "tocolo.h"
#include <stdio.h>

int main(void) {
    TocoloCounter *c = NULL;
    char *err = tocolo_v2_open("gpt-4o", NULL, 1, &c);
    if (err) { fprintf(stderr, "%s\\n", err); tocolo_v2_free(err); return 1; }
    uint64_t n = 0;
    const char *msg = "hello world";
    err = tocolo_v2_text_tokens(c, (const uint8_t *)msg, 11, &n);
    tocolo_v2_close(c);
    if (err) { fprintf(stderr, "%s\\n", err); tocolo_v2_free(err); return 1; }
    printf("%llu\\n", (unsigned long long)n);
    return 0;
}`,
  },
];

// Theme toggle
const rootEl = document.documentElement;
const themeBtn = document.getElementById("theme-toggle");
const themeIcon = document.getElementById("theme-icon");

function setTheme(theme, persist = false) {
  const valid = theme === "light" ? "light" : "dark";
  rootEl.setAttribute("data-theme", valid);
  themeIcon.textContent = valid === "dark" ? "\u2600" : "\u263E";
  themeBtn.setAttribute("aria-pressed", String(valid === "dark"));
  themeBtn.setAttribute(
    "aria-label",
    valid === "dark" ? "Switch to light theme" : "Switch to dark theme",
  );
  if (persist) {
    try { localStorage.setItem("tocolo-theme", valid); } catch {}
  }
}
// theme.js resolves the system preference or saved choice before first paint.
setTheme(rootEl.getAttribute("data-theme"));
themeBtn.addEventListener("click", () => {
  setTheme(rootEl.getAttribute("data-theme") === "dark" ? "light" : "dark", true);
});

// Quickstart tabs
const langTabs = document.getElementById("lang-tabs");
const langTabpanel = document.getElementById("lang-tabpanel");
const codeCaption = document.getElementById("code-caption");
const codeContent = document.getElementById("code-content");
const copyBtn = document.getElementById("copy-code");
const copyStatus = document.getElementById("copy-status");
let activeQuickstart = QUICKSTARTS[0];
let copyTimer = null;

function selectQuickstart(id, focusTab = false) {
  activeQuickstart = QUICKSTARTS.find((q) => q.id === id) || QUICKSTARTS[0];
  for (const btn of langTabs.querySelectorAll(".tab-btn")) {
    const isSel = btn.dataset.lang === activeQuickstart.id;
    btn.classList.toggle("active", isSel);
    btn.setAttribute("aria-selected", String(isSel));
    btn.tabIndex = isSel ? 0 : -1;
    if (isSel && focusTab) btn.focus();
  }
  if (langTabpanel) {
    langTabpanel.setAttribute("aria-labelledby", `tab-${activeQuickstart.id}`);
  }
  codeCaption.textContent = activeQuickstart.caption;
  codeContent.textContent = activeQuickstart.code;
}
for (let i = 0; i < QUICKSTARTS.length; i++) {
  const q = QUICKSTARTS[i];
  const btn = document.createElement("button");
  btn.type = "button";
  btn.id = `tab-${q.id}`;
  btn.setAttribute("role", "tab");
  btn.setAttribute("aria-controls", "lang-tabpanel");
  btn.className = "tab-btn";
  btn.dataset.lang = q.id;
  btn.textContent = q.label;
  btn.addEventListener("click", () => selectQuickstart(q.id));
  btn.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowRight") {
      ev.preventDefault();
      selectQuickstart(QUICKSTARTS[(i + 1) % QUICKSTARTS.length].id, true);
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      selectQuickstart(QUICKSTARTS[(i - 1 + QUICKSTARTS.length) % QUICKSTARTS.length].id, true);
    } else if (ev.key === "Home") {
      ev.preventDefault();
      selectQuickstart(QUICKSTARTS[0].id, true);
    } else if (ev.key === "End") {
      ev.preventDefault();
      selectQuickstart(QUICKSTARTS[QUICKSTARTS.length - 1].id, true);
    }
  });
  langTabs.append(btn);
}
selectQuickstart(QUICKSTARTS[0].id);

copyBtn.addEventListener("click", async () => {
  clearTimeout(copyTimer);
  try {
    await navigator.clipboard.writeText(activeQuickstart.code);
    copyBtn.textContent = "Copied!";
    if (copyStatus) copyStatus.textContent = `${activeQuickstart.label} quickstart copied to clipboard.`;
  } catch {
    const range = document.createRange();
    range.selectNodeContents(codeContent);
    const selection = window.getSelection();
    selection?.removeAllRanges();
    selection?.addRange(range);
    copyBtn.textContent = "Press Ctrl/Cmd + C";
    if (copyStatus) copyStatus.textContent = "Clipboard unavailable. Use your keyboard to copy the selected code.";
  }
  copyTimer = setTimeout(() => { copyBtn.textContent = "Copy code"; }, 1700);
});

// Model & Pricing Explorer (loaded from site/data.json)
let catalogModels = [];
let openRouterNames = new Map();
let activeFilter = "all";
let visibleLimit = 30;
const catSearch = document.getElementById("cat-search");
const catProvider = document.getElementById("cat-provider");
const catMethod = document.getElementById("cat-method");
const catTbody = document.getElementById("cat-tbody");
const catCount = document.getElementById("catalog-count");
const catMore = document.getElementById("cat-more");

function fmtInt(n) {
  return typeof n === "number" ? n.toLocaleString("en-US") : "—";
}
function fmtCtxShort(n) {
  if (typeof n !== "number" || n <= 0) return "—";
  if (n >= 1_000_000) {
    const m = n / 1_000_000;
    return `${Number.isInteger(m) ? m.toFixed(0) : m.toFixed(2).replace(/\.?0+$/, "")}M`;
  }
  if (n >= 1_000) {
    const k = n / 1_000;
    return `${Number.isInteger(k) ? k.toFixed(0) : k.toFixed(1).replace(/\.0$/, "")}k`;
  }
  return String(n);
}
function fmtUsdPerM(n) {
  if (typeof n !== "number") return "—";
  if (n === 0) return "$0.00";
  if (n < 0.1 || Math.round(n * 100) / 100 !== n) {
    return `$${n.toFixed(6).replace(/0+$/, "").replace(/\.$/, ".00")}`;
  }
  return `$${n.toFixed(2)}`;
}

// Mirrors the raw-text quality categories in Model::capabilities.
function textRoute(model) {
  if (model.backend === "o200k_base" || model.backend === "cl100k_base") return "bundled";
  return model.backend === "artifact" ? "artifact" : "estimate";
}

function canTry(model) {
  return textRoute(model) === "bundled" || model.backend === "claude";
}

// Use the same headings in narrow layouts, where each model gets a block.
function labelCells(row, body) {
  const columns = body.closest("table").tHead.rows[0].cells;
  for (const cell of row.cells) cell.dataset.label = columns[cell.cellIndex].textContent;
}

// Match a complete route only. Never turn a search for a free, batch or
// dated variant into a quote for a different release.
function catalogTarget(input) {
  const q = input.toLowerCase();
  const route = q.replace(/^openrouter\//, "");
  if (!q.includes("/") || route.startsWith("~") || (q !== route && route.includes(":"))) return;
  if (route === q) {
    // Match full IDs before synthesizing provider prefixes, as Rust does.
    // A hosted alias can use a different tokenizer from its checkpoint.
    const native = catalogModels.find(m => m.id === input) ||
      catalogModels.find(m => m.id.toLowerCase() === q) ||
      catalogModels.find(m => `${m.provider}/${m.id}`.toLowerCase() === q);
    if (native) return native.id;
  }
  const reviewed = openRouterNames.get(route);
  if (reviewed || !wasmMod) return reviewed;
  // The Rust resolver also knows ordinary provider prefixes. Ignore its
  // dated fallback, which describes a different raw-text quality.
  try {
    const { id } = JSON.parse(wasmMod.modelInfoJson(input));
    if (id.split("/").pop().toLowerCase() === route.split("/").pop()) return id;
  } catch {
    // Partial names remain searchable as substrings.
  }
}

function renderCatalog() {
  const input = catSearch.value.trim();
  const q = input.toLowerCase();
  // Accept decomposed Hangul in searches. Never normalize the playground input.
  const studySearch = ["korean", "한국어", "한글"].includes(q.normalize("NFC"));
  const target = catalogTarget(input);
  const prov = catProvider.value;
  const filtered = catalogModels.filter((m) => {
    if (prov && m.provider !== prov) return false;
    if (catMethod.value && textRoute(m) !== catMethod.value) return false;
    if (["embedding", "reranking"].includes(activeFilter) && m.task !== activeFilter) return false;
    if ((activeFilter === "korean" || studySearch) && !m.korean_study) return false;
    if (activeFilter === "video" && !m.video) return false;
    if (activeFilter === "vision" && !m.vision) return false;
    if (activeFilter === "audio" && !m.audio) return false;
    if (activeFilter === "pdf" && !m.pdf) return false;
    if (activeFilter === "priced" && m.in_usd == null && m.out_usd == null) return false;
    if (activeFilter === "tiered" && !m.tiered) return false;
    if (target) return m.id === target;
    if (q && !studySearch) {
      const hay = `${m.id} ${m.provider} ${m.task} ${m.backend} ${m.artifact || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const scope = filtered.length === catalogModels.length ? "model IDs" : "matches";
  catCount.textContent = `Showing ${Math.min(visibleLimit, filtered.length)} of ${filtered.length} ${scope}`;
  catTbody.textContent = "";
  const slice = filtered.slice(0, visibleLimit);
  if (slice.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.className = "muted";
    td.textContent = "No matches. Try another ID or reset the filters.";
    tr.append(td);
    catTbody.append(tr);
  } else {
    const frag = document.createDocumentFragment();
    for (const m of slice) {
      const tr = document.createElement("tr");
      const idTd = document.createElement("td");
      idTd.className = "model-id-cell";
      if (canTry(m)) {
        const tryModel = document.createElement("a");
        tryModel.href = "#playground";
        tryModel.textContent = m.id;
        tryModel.addEventListener("click", (event) => {
          event.preventDefault();
          pgModel.value = m.id;
          pgModel.dispatchEvent(new Event("change"));
          pgModel.focus({ preventScroll: true });
          document.getElementById("playground").scrollIntoView();
        });
        idTd.append(tryModel);
      } else {
        idTd.textContent = m.id;
      }
      const methodTd = document.createElement("td");
      const method = document.createElement("span");
      const route = textRoute(m);
      method.className = qualityBadgeClass(route === "estimate" ? "estimate" : "exact");
      method.textContent = { bundled: "exact · bundled", artifact: "exact · install", estimate: "estimate" }[route];
      methodTd.append(method);

      const provTd = document.createElement("td");
      provTd.textContent = m.provider;

      const taskTd = document.createElement("td");
      taskTd.className = "muted";
      taskTd.textContent = m.task.replaceAll("_", " ");

      const ctxTd = document.createElement("td");
      ctxTd.className = "num";
      ctxTd.textContent = fmtInt(m.ctx || m.max_in);
      if (m.max_in && m.ctx && m.max_in < m.ctx) {
        ctxTd.title = `Maximum input: ${fmtInt(m.max_in)}`;
        if (m.task === "embedding") ctxTd.textContent += ` (${fmtInt(m.max_in)} input)`;
      }

      const modTd = document.createElement("td");
      if (m.vision) {
        const b = document.createElement("span");
        b.className = "badge badge-mod";
        b.textContent = "IMG";
        b.title = `Vision: ${m.vision}`;
        modTd.append(b);
      }
      if (m.video) {
        const b = document.createElement("span");
        b.className = "badge badge-mod";
        b.textContent = "VID";
        b.title = `Video estimate: ${m.video}`;
        modTd.append(b);
      }
      if (m.audio) {
        const b = document.createElement("span");
        b.className = "badge badge-mod";
        b.textContent = "AUD";
        const parts = [];
        if (m.audio.input) parts.push(`in: ${m.audio.input}`);
        if (m.audio.output) parts.push(`out: ${m.audio.output}`);
        b.title = `Audio (${parts.join(", ") || "supported"})`;
        modTd.append(b);
      }
      if (m.pdf) {
        const b = document.createElement("span");
        b.className = "badge badge-mod";
        b.textContent = "PDF";
        b.title = `PDF: ${m.pdf}`;
        modTd.append(b);
      }
      if (m.tiered) {
        const b = document.createElement("span");
        b.className = "badge badge-formula";
        b.textContent = "tiered";
        modTd.append(b);
      }
      if (!modTd.childNodes.length) modTd.textContent = "—";

      const inTd = document.createElement("td");
      inTd.className = "num";
      inTd.textContent = fmtUsdPerM(m.in_usd);

      const outTd = document.createElement("td");
      outTd.className = "num";
      outTd.textContent = fmtUsdPerM(m.out_usd);

      const backTd = document.createElement("td");
      const code = document.createElement("code");
      code.textContent = m.backend;
      backTd.append(code);
      if (m.artifact && m.artifact !== m.id) {
        const file = document.createElement("div");
        file.className = "muted small";
        file.textContent = m.artifact;
        backTd.append(file);
      }

      tr.append(idTd, provTd, methodTd, taskTd, ctxTd, modTd, inTd, outTd, backTd);
      labelCells(tr, catTbody);
      frag.append(tr);
    }
    catTbody.append(frag);
  }
  catMore.classList.toggle("hidden", filtered.length <= visibleLimit);
  if (visibleLimit === 30) catTbody.closest(".table-wrap").scrollTop = 0;
}

async function loadCatalog() {
  try {
    const resp = await fetch("./data.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    catalogModels = data.models || [];
    openRouterNames = new Map(Object.entries(data.openrouter || {}));
    const version = document.getElementById("version-pill");
    version.textContent = `v${data.version}`;
    version.hidden = false;
    const s = data.stats;
    document.getElementById("hero-models-cta").textContent = `Browse ${s.models} model IDs`;
    document.getElementById("catalog-summary").textContent =
      `All ${s.models} IDs · ${s.embeddings} embeddings · ${s.rerankers} rerankers · ${s.vision} image · ${s.audio} audio · ${s.pdf} PDF · ${s.video} video · ${s.priced} priced`;

    // Keep the fallback options usable when the catalog cannot load.
    const selected = pgModel.value;
    const groups = [document.createElement("optgroup"), document.createElement("optgroup")];
    groups[0].label = "Exact · bundled";
    groups[1].label = "Estimate · reconstructed";
    for (const model of catalogModels.filter(canTry)) {
      const group = groups[Number(textRoute(model) === "estimate")];
      group.append(new Option(model.id, model.id));
    }
    pgModel.replaceChildren(...groups);
    pgModel.value = selected;
    const providers = [...new Set(catalogModels.map((m) => m.provider))].sort();
    for (const p of providers) {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      catProvider.append(opt);
    }
    renderCatalog();
  } catch (err) {
    catCount.textContent = `Could not load data.json (${err.message})`;
  }
}

let catSearchDebounce = null;
catSearch.addEventListener("input", () => {
  visibleLimit = 30;
  clearTimeout(catSearchDebounce);
  catSearchDebounce = setTimeout(renderCatalog, 120);
});
for (const filter of [catProvider, catMethod]) {
  filter.addEventListener("change", () => { visibleLimit = 30; renderCatalog(); });
}
document.getElementById("cat-reset").addEventListener("click", () => {
  catSearch.value = catProvider.value = catMethod.value = "";
  document.querySelector('[data-filter="all"]').click();
  catSearch.focus();
});
catMore.addEventListener("click", () => { visibleLimit += 60; renderCatalog(); });
for (const chip of document.querySelectorAll(".filter-chips .chip-btn")) {
  chip.addEventListener("click", () => {
    for (const c of document.querySelectorAll(".filter-chips .chip-btn")) {
      c.classList.remove("active");
      c.setAttribute("aria-pressed", "false");
    }
    chip.classList.add("active");
    chip.setAttribute("aria-pressed", "true");
    activeFilter = chip.dataset.filter;
    visibleLimit = 30;
    renderCatalog();
  });
}

// Live WebAssembly Playground
const wasmStatus = document.getElementById("wasm-status");
const pgModel = document.getElementById("pg-model");
const pgSpecial = document.getElementById("pg-special");
const pgInput = document.getElementById("pg-input");
const pgSpans = document.getElementById("pg-spans");
const byteNote = document.getElementById("byte-note");
const inputMeta = document.getElementById("input-meta");
const spansMeta = document.getElementById("spans-meta");
const mTokens = document.getElementById("m-tokens");
const mQuality = document.getElementById("m-quality");
const mMethod = document.getElementById("m-method");
const mCost = document.getElementById("m-cost");
const mContext = document.getElementById("m-context");
const mTime = document.getElementById("m-time");
const cmpOutput = document.getElementById("cmp-output");
const cmpSort = document.getElementById("cmp-sort");
const cmpTbody = document.getElementById("cmp-tbody");
const run1MbBtn = document.getElementById("run-1mb-btn");
const bench1MbOut = document.getElementById("bench-1mb-out");

const textEncoder = new TextEncoder();
const textDecoderStrict = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

function formatSpanBytes(slice) {
  try {
    return { text: textDecoderStrict.decode(slice), partial: false };
  } catch {
    const hex = Array.from(slice, (b) => b.toString(16).padStart(2, "0")).join(" ");
    return { text: `\u2039${hex}\u203A`, partial: true };
  }
}

let wasmMod = null;
let wasmEpoch = 0;
const counterCache = new Map();
const modelInfoCache = new Map();
const MAX_SPAN_CHARS = 16_384;
const AUTO_COMPARE_MAX_CHARS = 200_000;
const MAX_PLAYGROUND_CHARS = 4_000_000;

function utf8ByteLength(str) {
  let bytes = 0;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    if (c < 0x80) {
      bytes += 1;
    } else if (c < 0x800) {
      bytes += 2;
    } else if (c >= 0xd800 && c <= 0xdbff && i + 1 < str.length) {
      const next = str.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        bytes += 4;
        i += 1;
      } else {
        bytes += 3;
      }
    } else {
      bytes += 3;
    }
  }
  return bytes;
}

function resetWasmOnTrap(err) {
  if (typeof WebAssembly !== "undefined" && err instanceof WebAssembly.RuntimeError) {
    counterCache.clear();
    modelInfoCache.clear();
    wasmMod = null;
    run1MbBtn.disabled = true;
    wasmStatus.textContent = "WASM trapped — reinitializing\u2026";
    wasmStatus.className = "status-pill status-warn";
    setTimeout(() => { initWasm(++wasmEpoch); }, 50);
  }
}

function getCounter(modelId) {
  if (!counterCache.has(modelId)) {
    // Only the active counter is needed. Browsing the catalog should not
    // keep one native handle per visited model alive until navigation.
    for (const counter of counterCache.values()) counter.free();
    counterCache.clear();
    counterCache.set(modelId, new wasmMod.Counter(modelId, false));
  }
  return counterCache.get(modelId);
}

function getModelInfo(modelId) {
  if (!modelInfoCache.has(modelId)) {
    modelInfoCache.set(modelId, JSON.parse(wasmMod.modelInfoJson(modelId)));
  }
  return modelInfoCache.get(modelId);
}

window.addEventListener("pagehide", () => {
  for (const counter of counterCache.values()) {
    try { counter.free(); } catch {}
  }
  counterCache.clear();
});

function safeSlicePrefix(str, maxChars) {
  if (str.length <= maxChars) return str;
  let cut = maxChars;
  const code = str.charCodeAt(cut - 1);
  if (code >= 0xd800 && code <= 0xdbff) cut -= 1;
  return str.slice(0, cut);
}

function qualityBadgeClass(q) {
  if (q === "exact") return "badge badge-exact";
  if (q === "formula") return "badge badge-formula";
  return "badge badge-estimate";
}

function formatUsdShort(usdStr) {
  if (!usdStr) return "—";
  const num = Number(usdStr);
  if (!Number.isFinite(num)) return `$${usdStr}`;
  if (num === 0) return "$0.000000";
  // Preserve tiny positive prices, e.g. two tokens on text-embedding-3-small.
  if (num < 1e-7) return `$${usdStr.replace(/0+$/, "")}`;
  if (num < 0.0001) return `$${num.toFixed(7)}`;
  if (num < 0.01) return `$${num.toFixed(6)}`;
  return `$${num.toFixed(4)}`;
}

function updatePlayground() {
  const text = pgInput.value;
  clearTimeout(pgDebounce);
  const byteLen = text.length > MAX_PLAYGROUND_CHARS ? null : utf8ByteLength(text);
  inputMeta.textContent = byteLen === null ? "Over interactive limit" : `${byteLen.toLocaleString()} UTF-8 bytes`;
  if (!wasmMod) return;
  pgSpans.setAttribute("role", "group");
  byteNote.hidden = true;

  if (text.length > MAX_PLAYGROUND_CHARS) {
    for (const c of counterCache.values()) c.free();
    counterCache.clear();
    mTokens.textContent = "input too large";
    mQuality.textContent = "—";
    mQuality.className = "badge badge-estimate";
    mMethod.textContent = "—";
    mCost.textContent = "—";
    mCost.title = "";
    mContext.textContent = "—";
    mContext.classList.remove("context-overflow");
    mTime.textContent = "—";
    spansMeta.textContent = "Interactive limit exceeded";
    pgSpans.textContent = `Interactive browser counting is capped at ${(MAX_PLAYGROUND_CHARS / 1_000_000).toFixed(0)}M UTF-16 units to protect tab memory. Use the native CLI or estimate_file_sampled for multi-GB files.`;
    cmpTbody.textContent = "";
    return;
  }

  const modelId = pgModel.value;
  document.getElementById("bench-model").textContent = modelId;
  const allowAll = pgSpecial.querySelector('[value="allow_all"]');
  allowAll.disabled = modelId.startsWith("claude-");
  if (allowAll.disabled && pgSpecial.value === "allow_all") pgSpecial.value = "default";
  const special = pgSpecial.value;
  let counter;
  let countObj;
  let elapsedMs;
  try {
    counter = getCounter(modelId);
    const t0 = performance.now();
    if (special === "default") {
      countObj = JSON.parse(counter.recountJson(text));
    } else {
      counter.recountJson(""); // Drop any cached revision when switching modes.
      countObj = JSON.parse(counter.textWithSpecialJson(text, special));
    }
    elapsedMs = performance.now() - t0;
  } catch (err) {
    resetWasmOnTrap(err);
    mTokens.textContent = "error";
    mQuality.textContent = "—";
    mQuality.className = "badge badge-estimate";
    mMethod.textContent = "—";
    mCost.textContent = "—";
    mCost.title = "";
    mContext.textContent = "—";
    mContext.classList.remove("context-overflow");
    mTime.textContent = "—";
    spansMeta.textContent = "Tokenization error";
    pgSpans.textContent = `Could not count with ${modelId}: ${err.message}`;
    cmpTbody.textContent = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "muted";
    td.textContent = "Comparison unavailable while counting fails.";
    tr.append(td);
    cmpTbody.append(tr);
    return;
  }

  mTokens.textContent = countObj.tokens.toLocaleString("en-US");
  mQuality.textContent = countObj.quality;
  mQuality.className = qualityBadgeClass(countObj.quality);
  mMethod.textContent = countObj.method;
  mTime.textContent = elapsedMs === 0 ? "<1 ms" : elapsedMs < 1 ? `${(elapsedMs * 1000).toFixed(0)} \u00B5s` : `${elapsedMs.toFixed(2)} ms`;

  // Cost & Context
  try {
    const cost = JSON.parse(counter.costJson(JSON.stringify({ input: countObj.tokens })));
    mCost.textContent = formatUsdShort(cost.total_usd);
    mCost.title = `At the bundled rate: $${cost.total_usd} (${cost.tier})`;
  } catch {
    mCost.textContent = "unpriced";
    mCost.title = "";
  }

  try {
    const ctx = JSON.parse(counter.checkContextJson(countObj.tokens, 0));
    // This display budgets raw input with no output reservation. A separate
    // input cap can bind well before the combined context window.
    const limits = getModelInfo(modelId).limits;
    const cap = Math.min(limits?.max_input_tokens ?? Infinity, limits?.context_window ?? Infinity);
    const overflows = ctx.fits === false;
    mContext.classList.toggle("context-overflow", overflows);
    if (Number.isFinite(cap) && cap > 0) {
      const ratio = countObj.tokens / cap;
      const pct = (ratio * 100).toFixed(ratio < 0.01 ? 4 : 2);
      const over = Math.max(ctx.input_overflow || 0, ctx.context_overflow || 0);
      mContext.textContent = `${pct}% of ${fmtInt(cap)}` + (over ? ` (+${fmtInt(over)} over)` : "");
    } else {
      mContext.textContent = ctx.fits == null ? "unknown" : String(ctx.fits);
    }
  } catch {
    mContext.classList.remove("context-overflow");
    mContext.textContent = "—";
  }

  // Token spans visualization (only when special === default and backend supports spans)
  pgSpans.textContent = "";
  if (special !== "default") {
    spansMeta.textContent = `Special mode: ${special}`;
    const note = document.createElement("div");
    note.className = "muted";
    note.textContent = `Token-span highlighting runs in default mode. In "${special}" mode, ${modelId} counted ${countObj.tokens.toLocaleString()} tokens (${countObj.method}).`;
    pgSpans.append(note);
  } else {
    try {
      const spanTruncated = text.length > MAX_SPAN_CHARS;
      const spanInput = spanTruncated ? safeSlicePrefix(text, MAX_SPAN_CHARS) : text;
      const spanBytes = textEncoder.encode(spanInput);
      const spans = JSON.parse(counter.tokenSpansJson(spanInput));
      const maxRender = 600;
      const limit = Math.min(spans.length, maxRender);
      const frag = document.createDocumentFragment();
      if (limit) pgSpans.setAttribute("role", "list");
      for (let i = 0; i < limit; i++) {
        const [start, end] = spans[i];
        const span = document.createElement("span");
        const formatted = formatSpanBytes(spanBytes.subarray(start, end));
        span.className = formatted.partial ? `tok tok-${i % 6} tok-bytes` : `tok tok-${i % 6}`;
        if (formatted.partial) byteNote.hidden = false;
        if (formatted.text.includes("\n") && formatted.text.trim() === "") span.classList.add("tok-break");
        span.textContent = formatted.text;
        span.setAttribute("role", "listitem");
        span.tabIndex = i === 0 ? 0 : -1;
        const preview = formatted.text.replace(/\n/g, "\\n").replace(/\t/g, "\\t");
        const metaText = formatted.partial
          ? `Token #${i + 1} \u00B7 partial UTF-8 bytes [${start}, ${end}) (${end - start} B)`
          : `Token #${i + 1} \u00B7 bytes [${start}, ${end}) (${end - start} B)`;
        span.title = metaText;
        span.dataset.meta = metaText;
        span.setAttribute("aria-label", `${metaText}: ${preview}`);
        frag.append(span);
      }
      if (spanTruncated || spans.length > maxRender) {
        const more = document.createElement("div");
        more.className = "muted small spans-more";
        more.setAttribute("role", "listitem");
        more.textContent = spanTruncated
          ? `Preview tokenized separately. The last boundary may differ from the full input.`
          : `... showing first ${maxRender.toLocaleString()} of ${spans.length.toLocaleString()} exact token spans.`;
        frag.append(more);
      }
      pgSpans.append(frag);
      spansMeta.textContent = spanTruncated
        ? `Prefix preview · ${limit.toLocaleString()} spans`
        : limit ? "Select a token for byte offsets" : "Enter text to see tokens";
    } catch (err) {
      resetWasmOnTrap(err);
      const msg = String(err?.message || err);
      const isUnsupported = /not supported|count-only|unsupported/i.test(msg);
      if (isUnsupported && modelId.startsWith("claude-")) {
        spansMeta.textContent = "Count only";
        const note = document.createElement("div");
        note.className = "muted";
        note.textContent = `${modelId} uses a reconstructed tokenizer that estimates totals without exposing byte spans. Choose a bundled exact model to inspect the boundaries.`;
        pgSpans.append(note);
      } else if (isUnsupported) {
        spansMeta.textContent = "Span extraction unavailable";
        const note = document.createElement("div");
        note.className = "muted";
        note.textContent = `${modelId} (${countObj.method}) does not expose exact source byte spans. Switch to gpt-4o, gpt-5, or text-embedding-3-small to inspect live colored byte spans.`;
        pgSpans.append(note);
      } else {
        spansMeta.textContent = "Span extraction error";
        const note = document.createElement("div");
        note.className = "muted";
        note.textContent = `Could not extract token spans for ${modelId}: ${msg}`;
        pgSpans.append(note);
      }
    }
  }

  document.getElementById("cmp-note").hidden = special === "default";
  updateComparison(byteLen);
}

// Changing the output budget or sort order must also invalidate a manual comparison.
function updateComparison(byteLen) {
  const text = pgInput.value;
  if (!wasmMod || text.length > MAX_PLAYGROUND_CHARS) return;
  if (text.length > AUTO_COMPARE_MAX_CHARS) {
    byteLen ??= utf8ByteLength(text);
    cmpTbody.textContent = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "muted";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-secondary btn-sm";
    btn.textContent = `Compare ${COMPARE_MODELS.length} models on this ${(byteLen / 1024).toFixed(0)} KiB input`;
    btn.addEventListener("click", () => {
      btn.disabled = true;
      btn.textContent = "Comparing\u2026";
      setTimeout(() => { if (btn.isConnected) renderComparison(text); }, 16);
    });
    td.append("Auto-comparison paused for large input (>200K UTF-16 units) to keep typing responsive. ", btn);
    tr.append(td);
    cmpTbody.append(tr);
  } else {
    renderComparison(text);
  }
}

function renderComparison(text) {
  if (!wasmMod) return;
  try {
    const outTok = Number(cmpOutput.value) || 0;
    const rows = JSON.parse(
      wasmMod.compareTextJson(
        JSON.stringify(COMPARE_MODELS),
        text,
        JSON.stringify({
          exact_text: false,
          output_tokens: outTok,
          sort_by_cost: cmpSort.checked,
        }),
      ),
    );
    cmpTbody.textContent = "";
    const frag = document.createDocumentFragment();
    for (const r of rows) {
      const tr = document.createElement("tr");
      const tdModel = document.createElement("td");
      tdModel.className = "model-id-cell";
      tdModel.textContent = r.model;

      const tdProv = document.createElement("td");
      tdProv.textContent = r.provider;

      const tdTok = document.createElement("td");
      tdTok.className = "num";
      tdTok.textContent = r.tokens.toLocaleString("en-US");

      const tdQual = document.createElement("td");
      const qb = document.createElement("span");
      qb.className = qualityBadgeClass(r.quality);
      qb.textContent = r.quality;
      tdQual.append(qb);

      const tdMethod = document.createElement("td");
      const mc = document.createElement("code");
      mc.textContent = r.method;
      tdMethod.append(mc);

      const tdCtx = document.createElement("td");
      tdCtx.className = "num";
      const fit = r.fits_context == null ? "unknown" : r.fits_context ? "fits" : "over limit";
      tdCtx.textContent = `${fmtCtxShort(r.context_window)} / ${fit}`;
      tdCtx.classList.toggle("context-overflow", r.fits_context === false);

      const tdUsd = document.createElement("td");
      tdUsd.className = "num";
      tdUsd.textContent = formatUsdShort(r.estimated_cost_usd);
      if (r.estimated_cost_usd) tdUsd.title = `$${r.estimated_cost_usd}`;

      tr.append(tdModel, tdProv, tdTok, tdQual, tdMethod, tdCtx, tdUsd);
      labelCells(tr, cmpTbody);
      frag.append(tr);
    }
    cmpTbody.append(frag);
  } catch (err) {
    resetWasmOnTrap(err);
    cmpTbody.textContent = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "muted";
    td.textContent = `Comparison error: ${err.message}`;
    tr.append(td);
    cmpTbody.append(tr);
  }
}

run1MbBtn.addEventListener("click", () => {
  if (!wasmMod) return;
  run1MbBtn.disabled = true;
  run1MbBtn.textContent = "Running 1 MB benchmark...";
  setTimeout(() => {
    try {
      const modelId = pgModel.value;
      const counter = getCounter(modelId);
      const chunk =
        "fn tokenize_stream(buf: &str) -> u64 {\n    // Zero-copy UTF-8 scanner with stratified sampling.\n    let msg = \"日本語のテキストと Français & Español — offline multi-GB/s\";\n    (buf.len() + msg.len()) as u64\n}\n" +
        "The quick brown fox jumps over the lazy dog while verifying exact token boundaries and confidence intervals.\n\n";
      const docBytes = 1_000_000;
      const chunkBytes = textEncoder.encode(chunk).length;
      const doc = chunk.repeat(Math.floor(docBytes / chunkBytes)) + " ".repeat(docBytes % chunkBytes);

      // Warm both paths, alternate order and report equal-sized samples.
      const full = () => Number(counter.textTokens(doc));
      const sample = () => JSON.parse(counter.estimateSampledJson(doc));
      const fullTokens = full();
      const sampled = sample();
      const timings = new Map([[full, []], [sample, []]]);
      for (let round = 0; round < 5; round++) {
        for (const operation of round % 2 ? [full, sample] : [sample, full]) {
          const start = performance.now();
          operation();
          timings.get(operation).push(performance.now() - start);
        }
      }
      const median = operation => timings.get(operation).sort((a, b) => a - b)[2];
      const fullMs = median(full);
      const sampMs = median(sample);
      if (!fullMs || !sampMs) throw new Error("Browser timer resolution is too coarse.");

      const errPct = fullTokens > 0 ? (Math.abs(sampled.tokens - fullTokens) / fullTokens) * 100 : 0;
      const fullMbS = (docBytes / 1_000_000) / (fullMs / 1000);
      const sampGbS = (docBytes / 1_000_000_000) / (sampMs / 1000);
      const speedup = fullMs / sampMs;

      const kpis = [
        {
          label: `Full input (${modelId}, ${counter.quality()})`,
          val: `${fullMs.toFixed(2)} ms`,
          sub: `${fullTokens.toLocaleString()} tok \u00B7 ${fullMbS.toFixed(0)} MB/s`,
        },
        {
          label: sampled.exact_fallback ? "Full input fallback" : "Sampled estimate",
          val: `${sampMs.toFixed(2)} ms`,
          sub: `${sampled.tokens.toLocaleString()} tok \u00B7 ${sampGbS.toFixed(2)} GB/s`,
        },
        {
          label: "Difference from full count",
          val: `${errPct.toFixed(2)}%`,
          sub: sampled.exact_fallback ? "No sampling" : `Nominal 95% interval [${sampled.lower_bound_95.toLocaleString()}, ${sampled.upper_bound_95.toLocaleString()}]`,
        },
        {
          label: "Full / estimator time",
          val: `${speedup.toFixed(2)}\u00D7`,
          sub: sampled.exact_fallback ? "Entire input counted" : `Windows ${(sampled.sampled_bytes / 1024).toFixed(1)} KiB (${((sampled.sampled_bytes / docBytes) * 100).toFixed(1)}%)`,
        },
      ];
      bench1MbOut.textContent = "";
      for (const k of kpis) {
        const div = document.createElement("div");
        div.className = "bench-kpi";
        const l = document.createElement("div");
        l.className = "k-label";
        l.textContent = k.label;
        const v = document.createElement("div");
        v.className = "k-val";
        v.textContent = k.val;
        const s = document.createElement("div");
        s.className = "k-sub";
        s.textContent = k.sub;
        div.append(l, v, s);
        bench1MbOut.append(div);
      }
      bench1MbOut.classList.remove("hidden");
    } catch (err) {
      resetWasmOnTrap(err);
      bench1MbOut.textContent = "";
      const errBox = document.createElement("div");
      errBox.className = "bench-error";
      errBox.setAttribute("role", "alert");
      errBox.textContent = `Benchmark failed: ${err.message}`;
      bench1MbOut.append(errBox);
      bench1MbOut.classList.remove("hidden");
    } finally {
      run1MbBtn.disabled = !wasmMod;
      run1MbBtn.textContent = "Run 1 MB test";
    }
  }, 16);
});

for (const btn of document.querySelectorAll(".preset-bar .chip-btn")) {
  btn.addEventListener("click", () => {
    const key = btn.dataset.preset;
    if (PRESETS[key]) {
      pgInput.value = PRESETS[key];
      if (key === "special") pgSpecial.value = "allow_all";
      else pgSpecial.value = "default";
      updatePlayground();
    }
  });
}

function setActiveSpan(target) {
  if (!target || !target.classList?.contains("tok")) return;
  for (const el of pgSpans.querySelectorAll(".tok[tabindex='0']")) {
    el.tabIndex = -1;
  }
  target.tabIndex = 0;
  if (target.dataset.meta) spansMeta.textContent = target.dataset.meta;
}
pgSpans.addEventListener("pointerover", (ev) => {
  const tok = ev.target.closest?.(".tok");
  if (tok && tok.dataset.meta) spansMeta.textContent = tok.dataset.meta;
});
pgSpans.addEventListener("focusin", (ev) => {
  const tok = ev.target.closest?.(".tok");
  if (tok) setActiveSpan(tok);
});
pgSpans.addEventListener("click", (ev) => {
  const tok = ev.target.closest?.(".tok");
  if (tok) setActiveSpan(tok);
});
pgSpans.addEventListener("keydown", (ev) => {
  const tok = ev.target.closest?.(".tok");
  if (!tok) return;
  const items = Array.from(pgSpans.querySelectorAll(".tok"));
  const idx = items.indexOf(tok);
  if (idx === -1) return;
  let nextIdx = -1;
  if (ev.key === "ArrowRight" || ev.key === "ArrowDown") nextIdx = Math.min(items.length - 1, idx + 1);
  else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") nextIdx = Math.max(0, idx - 1);
  else if (ev.key === "Home") nextIdx = 0;
  else if (ev.key === "End") nextIdx = items.length - 1;
  if (nextIdx >= 0 && nextIdx !== idx) {
    ev.preventDefault();
    setActiveSpan(items[nextIdx]);
    items[nextIdx].focus();
  }
});

let pgDebounce = null;
pgInput.addEventListener("input", () => {
  const text = pgInput.value;
  inputMeta.textContent =
    text.length <= 50_000
      ? `${utf8ByteLength(text).toLocaleString()} UTF-8 bytes`
      : "Counting…";
  clearTimeout(pgDebounce);
  pgDebounce = setTimeout(updatePlayground, 80);
});
document.getElementById("pg-clear").addEventListener("click", () => {
  pgInput.value = "";
  updatePlayground();
  pgInput.focus();
});
pgModel.addEventListener("change", () => {
  bench1MbOut.classList.add("hidden");
  updatePlayground();
});
pgSpecial.addEventListener("change", updatePlayground);
cmpOutput.addEventListener("change", () => updateComparison());
cmpSort.addEventListener("change", () => updateComparison());

// Development uses the full package. Pages replaces this constant with
// content-addressed paths. Only static files are fetched, before editing.
const SITE_ASSETS = null;

async function staticBytes(path, compressed = false) {
  const response = await fetch(path, {cache: "force-cache"});
  if (!response.ok) throw new Error(`Asset unavailable (${response.status})`);
  const body = compressed
    ? new Response(response.body.pipeThrough(new DecompressionStream("gzip")))
    : response;
  return new Uint8Array(await body.arrayBuffer());
}

async function initWasm(epoch = 0) {
  try {
    const glue = SITE_ASSETS?.glue ?? "./pkg/tocolo.js";
    const url = epoch > 0 ? `${glue}?r=${epoch}` : glue;
    const mod = await import(url);
    if (SITE_ASSETS) {
      const gzip = typeof DecompressionStream === "function";
      const entries = Object.entries(SITE_ASSETS.tables);
      const [binary, ...tables] = await Promise.all([
        staticBytes(gzip ? SITE_ASSETS.gzip : SITE_ASSETS.wasm, gzip),
        ...entries.map(([, path]) => staticBytes(path)),
      ]);
      await mod.default({module_or_path: binary});
      entries.forEach(([name], i) => mod.installOpenAiTable(name, tables[i]));
    } else {
      await mod.default();
      if (typeof mod.installOpenAiTable === "function") {
        const names = ["cl100k_base", "o200k_base"];
        const tables = await Promise.all(
          names.map((name) => staticBytes(`./pkg/${name}.bin.zst`)),
        );
        names.forEach((name, i) => mod.installOpenAiTable(name, tables[i]));
      }
    }
    wasmMod = mod;
    wasmStatus.textContent = "Running locally";
    wasmStatus.className = "status-pill status-ready";
    run1MbBtn.disabled = false;
    if (catSearch.value) renderCatalog();
  } catch (err) {
    wasmStatus.textContent = "Counter unavailable";
    wasmStatus.className = "status-pill status-warn";
    spansMeta.textContent = "WebAssembly failed to load";
    pgSpans.textContent = "Reload the page to retry, or use the CLI in the quickstart below. Counting requires WebAssembly.";
    cmpTbody.textContent = "";
    return;
  }
  // After a trap, wait for the next edit. Replaying the same input can
  // repeatedly trap and import a fresh module every 50 ms.
  if (epoch === 0) updatePlayground();
}

export const ready = Promise.all([loadCatalog(), initWasm()]);
