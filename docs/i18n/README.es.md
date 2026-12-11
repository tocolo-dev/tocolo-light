# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · **Español** · [Français](README.fr.md) · [한국어](README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 455 Models · 185 Artifacts](https://img.shields.io/badge/catalog-455%20models%20%C2%B7%20185%20artifacts-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** es una biblioteca en Rust puro bajo licencia MIT para **conteo de tokens sin conexión y consciente del modelo, extracción exacta de rangos de bytes UTF-8, presupuestación de solicitudes API estructuradas, perfilado de prompts, cálculo multimodal y estimación de costos** en **455 modelos abiertos y cerrados**. Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go y WebAssembly comparten exactamente el mismo núcleo de conteo compilado—realizando **cero llamadas de red** en la ruta de conteo y sin requerir claves API, CMake, toolchains de C++ ni pesos de modelos.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Arquitectura de doble vía de Lexcount" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **Navegación rápida**: [Catálogo de modelos](../models.md) · [Precisión y cobertura](../coverage.md) · [Guía de funciones](../application.md) · [Arquitectura](../architecture.md) · [Para agentes de IA (`llms.txt`)](../../llms.txt) · [Guía de colaboradores y agentes (`AGENTS.md`)](../../AGENTS.md)

## ¿Por qué Lexcount? (Y en qué se diferencia de los tokenizadores)

La mayoría de las bibliotecas de tokenización (`tiktoken`, Hugging Face `tokenizers`, `gigatoken`) están diseñadas para **codificar texto en IDs de tokens `Vec<u32>` para inferencia o entrenamiento de modelos**, lo que obliga a los desarrolladores de aplicaciones a combinar bibliotecas separadas para modelos cerrados (Claude, Gemini, Grok), plantillas de chat/herramientas, imágenes/audio/PDF, verificación de ventanas de contexto y cálculo de facturación.

Lexcount está diseñado específicamente para la **capa previa de conteo, presupuestación y análisis de costos**, y expone **dos vías de conteo complementarias** en un solo núcleo sin red:

- **Vía 1 — Núcleo exacto y consciente del modelo (`0.8–6.9 GB/s`)**: Para prompts, solicitudes API, turnos de chat, fragmentación RAG, rangos UTF-8 exactos `token_spans`, deltas SSE en streaming y conciliación de costos. Evita asignar `Vec<u32>` y ejecuta 16 familias de tokenizadores en Rust puro con `quality` explícita (`exact`, `formula` o `estimate`).
- **Vía 2 — Núcleo de muestreo estratificado `<1%` (`83–337 GB/s` RAM · `142–311 GB/s` Disco)**: Para documentos de varios megabytes, repositorios de código y archivos de varios GB en disco (`pread` / `seek_read` en ~1 MB de RAM). Usa muestreo de árbol binario con jitter + un halo contextual de 32 bytes para devolver intervalos de confianza calibrados del 95%. Para controles estrictos de admisión, `check_context_sampled` solo cortocircuita sobre cotas matemáticamente probadas y escala a la Vía 1 en el resto de casos (con `provisional: true` en modelos estimados); quienes acepten riesgo estadístico pueden optar por `check_context_sampled_provisional` / `--provisional-budget`.

| Capacidad | **Lexcount** | `tiktoken` | HF `tokenizers` | `gigatoken` |
| :--- | :---: | :---: | :---: | :---: |
| **Enfoque principal** | Conteo, rangos, presupuesto y tarifas | Codificación de IDs OpenAI | Codificación general de IDs | Codificación BPE de alta velocidad |
| **Modelos cerrados + abiertos** (OpenAI, Claude, Gemini, Grok, Qwen, Llama, Mistral, Gemma, DeepSeek…) | **455 modelos / 16 motores** | Solo OpenAI BPE | Solo `tokenizer.json` abiertos | Solo vocabularios BPE |
| **Solicitudes estructuradas, herramientas, caché de prompts y multimodal** (imagen/audio/PDF/video) | **Integrado** | No | No | No |
| **Tarifas sin conexión, perfilado de prompts, fragmentación, recorte y streaming** | **Integrado** | No | No | No |
| **Muestreo `<1%` submilisegundo + conteo en disco `pread` (~1 MB RAM)** | **Integrado (todos los motores)** | No | No | No |
| **Rust puro · 0 CMake · 10 destinos + WASM en navegador** | **Sí** | Rust/Python | Rust/Python/Node | Rust/Python |
| **`encode()` / `decode()` de IDs de vocabulario** | No *(por diseño)* | Sí | Sí | Sí |

El catálogo integrado (**instantánea de diciembre de 2026**: `models.dev` + revisiones de origen fijadas con SHA-256) cubre **455 identificadores de modelos** y **185 artefactos de tokenizador fijados** de OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI y checkpoints de voz/embeddings—incluyendo **155 perfiles de imagen, 98 de audio, 73 de PDF, 120 plantillas de chat verificadas y 247 modelos con tarifas (42 con tramos de contexto largo)**.

## Capacidades principales

- **Motores nativos 100% en Rust puro y control de tokens especiales**: Compilación por defecto sin CMake que cubre `o200k_base`/`cl100k_base` integrados, Hugging Face `tokenizer.json` en Rust puro (ByteLevel BPE, Metaspace BPE, WordPiece y Unigram en los 160 artefactos `tokenizer.json` fijados con 100% de paridad verificada), SentencePiece en Rust puro, Tekken/tiktoken BPE, DFA reconstruido de Claude, Gemini 4, Grok, Kimi, DashScope e Inkling H200K—además de `Counter::from_tokenizer_bytes` para tokenizadores privados y control explícito `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` (`text_with_special`).
- **Doble vía de rendimiento (exacto multi-GB/s + muestreo universal con halo de 32 B y muestreo en disco `pread`)**: El conteo exacto escala en núcleos simétricos y asimétricos (**0.8–6.9 GB/s** en entradas de 16 MB; **2.5×–42× más rápido** en 1 núcleo y **30×–286× más rápido** en 18 núcleos frente a `encode_fast` monohilo de Hugging Face `tokenizers`, y **4×–26× más rápido** en multinúcleo frente a `encode_batch_fast` multihilo en lotes de 1,024 documentos). Para textos enormes y archivos de varios GB en disco, `estimate_sampled` y `estimate_file_sampled` alcanzan **83–337 GB/s** en 16 MB de RAM (**0.01%–0.03% de error real**, leyendo 32 KB) y **142–311 GB/s** directamente en archivos heterogéneos de 512 MB en disco (~1 MB RAM).
- **Solicitudes estructuradas, caché de prompts, perfilado y comparación**: `Request` / `RequestCount` canónico con desglose por partida `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) más los campos de nivel superior `cached_input_tokens` y `warnings`, atribución de tokens y costo por sección con `profile_request`, comparación multi-modelo con `compare`, y adaptadores para **OpenAI Chat Completions y Responses**, **Anthropic Messages** (con seguimiento de puntos de corte `cache_control`), **Google Gemini `generateContent`** y plantillas de chat multi-turno abiertas. *(Nota: los campos `reasoning_content` con contenido se incluyen en el conteo de mensajes.)*
- **Presupuestación, fragmentación, recorte, rangos y streaming**: `text_batch` paralelo rápido, `fits()` con cortocircuito O(1), `truncate()` en una sola pasada, rangos exactos de bytes UTF-8 `token_spans()`, `chunk_with()` con solapamiento y límites semánticos, `trim_request()` que preserva pares de herramientas, `BatchPlanner` con límite de costo, `ModelLimits::check()` y `StreamCounter` incremental (O(N) amortizado en prosa con límites de vaciado) para deltas SSE en vivo.
- **Análisis de costos sin conexión personalizable**: `PriceSheet` con aritmética entera exacta en billonésimas de dólar (10⁻¹² USD), compatible con instantáneas integradas, hojas personalizadas/combinadas, descuentos por lotes y tramos de contexto largo.
- **Entradas multimodales y conteo de repositorios**: Dimensiones/cabeceras de imagen (bytes y archivos), PDF nativos (con alertas de PDF escaneado), lectura de cabeceras de audio PCM/WAV/FLAC/OGG-Opus/MP3 (con remuestreo opcional), estimación de fotogramas de video y conteo paralelo de directorios respetando `.gitignore` (`lexcount count-dir`, con `--sampled` para archivos grandes).
- **Resolución inteligente de alias**: Resuelve IDs exactos, coincidencias sin distinguir mayúsculas, prefijos de pasarela/proveedor (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`) e instantáneas fechadas (degradando automáticamente los respaldos de instantánea a `estimate`).

## Benchmarks

Medido en Apple M5 Max (18 núcleos), Rust `1.100`, perfil release (`--features parallel,hf-tokenizers`), informando medianas consistentes en **GB/s decimales (10⁹ B/s)**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount exacto en Rust puro frente a Hugging Face tokenizers 0.22" src="../assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-dual-path-light.svg">
    <img alt="Rendimiento exacto multimotor y de muestreo de doble vía de Lexcount" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> **Transparencia de benchmarks**: Lexcount calcula conteos exactos de tokens (`u64`) sin asignar un arreglo de IDs `Vec<u32>`. Hugging Face `tokenizers` v0.22 no tiene una API dedicada solo a conteo, por lo que la línea base invoca `encode_fast(text, false).len()` / `encode_batch_fast(..., false)` (su modo más rápido, omitiendo el seguimiento de desplazamientos), con 100% de igualdad exacta verificada (`lexcount == hf_tokenizers`) en cada modelo. Reproduce cada cifra localmente:
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>Tablas completas de benchmarks (Exacto 1c / 18c, Operaciones de planificación, Muestreo 16 MB y 512 MB, y Corpus real de repositorio de 5.09 MB)</strong></summary>

### Rendimiento exacto multimotor (GB/s decimales)

| Modelo / Motor | Latencia 82 B | 16 MB ASCII (1 núcleo) | 16 MB ASCII (18 núcleos) | 16 MB Unicode mixto (18 núcleos) |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (`tokenizer.json` BPE nativo) | 0.20 µs | 0.56 GB/s | **6.91 GB/s** | 4.21 GB/s |
| `Llama-3.3-70B` (`tokenizer.json` BPE nativo) | 0.19 µs | 0.52 GB/s | **6.68 GB/s** | 5.16 GB/s |
| `text-embedding-3-small` (`cl100k_base`, BPE integrado) | 0.17 µs | 0.57 GB/s | **6.55 GB/s** | 4.25 GB/s |
| `gpt-4o` (`o200k_base`, BPE integrado) | 0.21 µs | 0.47 GB/s | **5.99 GB/s** | 3.78 GB/s |
| `zai-org/GLM-5.3-Flash` (`tokenizer.json` BPE nativo) | 0.21 µs | 0.43 GB/s | **5.57 GB/s** | 4.35 GB/s |
| `mistral-large-2512` (Tekken BPE nativo) | 0.24 µs | 0.49 GB/s | **5.56 GB/s** | 3.43 GB/s |
| `DeepSeek-V4.1-Flash` (BPE nativo en 3 etapas) | 0.25 µs | 0.39 GB/s | **5.21 GB/s** | 1.78 GB/s |
| `claude-opus-5-5` (DFA reconstruido) | 0.62 µs | 0.47 GB/s | **4.96 GB/s** | 3.29 GB/s |
| `bge-large-en-v1.5` (WordPiece nativo) | 0.28 µs | 0.32 GB/s | **3.80 GB/s** | 1.15 GB/s |
| `gemma-4-12B-it` (Metaspace BPE nativo) | 0.22 µs | 0.20 GB/s | **2.58 GB/s** | 2.52 GB/s |
| `Amazon-FMR/Ergo` (Metaspace BPE nativo) | 0.38 µs | 0.18 GB/s | **2.38 GB/s** | 2.64 GB/s |
| `gemini-2.5-pro` (SentencePiece BPE en Rust puro) | 0.60 µs | 0.12 GB/s | **1.55 GB/s** | 1.72 GB/s |
| `bge-m3` (Unigram Viterbi nativo) | 0.43 µs | 0.06 GB/s | **0.82 GB/s** | 0.46 GB/s |

### Operaciones de planificación y streaming

| Operación | Mediana | Notas |
| :--- | ---: | :--- |
| `text_batch` (1,024 docs, `rayon`) | 0.18–0.24 ms | ~4.2–5.5M docs/s |
| `fits()` cortocircuito O(1) (265 KB) | <0.001 µs | Omite la tokenización mediante cotas de longitud |
| `truncate()` con sugerencia de prefijo en una pasada (265 KB → 128 tok) | 4.88–5.25 µs | Sin decodificar todo el documento |
| `chunk_with()` (271 KB → párrafos de 512 tok) | 1.01–1.06 ms | Fragmentador `token_spans` O(N) en una pasada |
| `trim_request()` (120 turnos, 12.9k → 4.3k tok) | 0.34–0.36 ms | Búsqueda exacta guiada por estimación, segura con pares de herramientas |
| `StreamCounter` (200 deltas SSE) | 0.08–0.09 ms | Reanálisis incremental de fronteras |

### Vía 2 — Muestreo estratificado (Halo 32B + acceso a disco `pread`)

| Modelo | Exacto (16 MB RAM) | `estimate_sampled` (16 MB RAM, 32 KB leídos) | Error real (IC 95%) | Error en corpus real de repo 5.09 MB | Disco heterogéneo 512 MB (`pread`, ~1 MB RAM) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4.95 ms (3.30 GB/s) | **0.05 ms (305.5 GB/s)** | **0.01%** (±0.04%) | **0.21%** (±0.63%) | **1.73 ms (311.1 GB/s)** |
| `gpt-4o` | 4.17 ms (3.92 GB/s) | **0.11 ms (144.8 GB/s)** | **0.01%** (±0.05%) | **0.31%** (±0.70%) | **1.87 ms (289.2 GB/s)** |
| `Qwen/Qwen3.8-27B` | 3.87 ms (4.23 GB/s) | **0.20 ms (83.5 GB/s)** | **0.01%** (±0.05%) | **0.38%** (±0.81%) | **2.25 ms (240.1 GB/s)** |
| `google/gemma-4-12B-it` | 5.97 ms (2.74 GB/s) | **0.05 ms (336.9 GB/s)** | **0.02%** (±0.05%) | **0.38%** (±0.79%) | **3.58 ms (150.8 GB/s)** |
| `gemini-2.5-pro` | 9.47 ms (1.73 GB/s) | **0.12 ms (131.0 GB/s)** | **0.02%** (±0.05%) | **0.40%** (±0.79%) | **3.80 ms (141.9 GB/s)** |
| `BAAI/bge-m3` | 32.27 ms (0.51 GB/s) | **0.19 ms (85.3 GB/s)** | **0.03%** (±0.04%) | **0.47%** (±0.77%) | **3.37 ms (160.2 GB/s)** |

</details>

## Inicio rápido en Rust

```toml
[dependencies]
lexcount = "2.0" # Desde un clon local: lexcount = { path = "../lexcount" }
# Características opcionales: cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# Compilación mínima solo texto / sin sistema de archivos: default-features = false, features = ["bundled-openai", "portable-spm"]
```

```rust
use lexcount::{
    BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
    Usage,
};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);

    // Conteo por lotes, comprobación de contexto y empaquetado determinista
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // Fragmentación con solapamiento por párrafos y conteo incremental en streaming
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // Estimación de costos sin conexión exacta y personalizable
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

Usa `CounterPool` para compartir tokenizadores verificados cargados entre modelos e hilos, `Counter::from_artifact_bytes` para artefactos fijados en memoria o `Counter::from_tokenizer_bytes` para tokenizadores privados o no listados. Configurar `exact_text: true` rechaza cualquier respaldo por proxy o instantánea.

## Bindings multilenguaje

Todos los bindings nativos enlazan con la misma ABI C versionada (`lexcount_v2_*`, definida en [bindings/include/lexcount.h](../../bindings/include/lexcount.h)). Compila la biblioteca compartida una sola vez con `cargo build --release --locked --features ffi,parallel --lib`.

### Python y Node.js / TypeScript

Compila los paquetes nativos para tu host desde el repositorio (requiere Rust, Python 3.11+, Node 20+, npm; no requiere CMake/C++):

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "hola mundo"])
    spans = model.token_spans("hello world")  # [(0, 5), (5, 11)]
    profile = model.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(counts, spans, profile["total"], profile["sections"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Hello world"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "hola mundo"]);
  console.log(counts, counter.tokenSpans("hello world"));
  console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Hello world"));
  const stream = counter.stream();
  try {
    stream.push("Hello ");
    console.log(stream.push("world"), stream.finish());
  } finally {
    stream.close();
  }
} finally {
  counter.close();
}
// Compatible con Explicit Resource Management (`using counter = ...`) en TypeScript 5.2+ / Node 24+.
```

Python y Node también incluyen provisión de caché sin conexión usando solo la biblioteca estándar (`from lexcount import cache; cache.install("Qwen/Qwen3-8B", "./tokenizers")` o `import { installTokenizer } from "lexcount-native/cache"`), definiciones de tipos ([Python `.pyi`](../../bindings/python/lexcount/__init__.pyi), [TypeScript `.d.ts`](../../bindings/node/index.d.ts)) y `from_tokenizer_bytes` / `from_tokenizer_file`.

### C, C++17, Swift, Ruby y Go

| Lenguaje | Punto de entrada | Ejemplo |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | ABI C `lexcount_v2_*` directa con `lexcount_v2_free` explícito |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | Wrapper RAII solo cabecera (header-only) (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | Paquete SwiftPM (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | Wrapper `Fiddle` de la biblioteca estándar sin dependencias externas (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | Wrapper cgo idiomático (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

```cpp
// C++17 (solo cabecera: -Ibindings/include -Ibindings/cpp -llexcount)
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift (paquete SwiftPM en bindings/swift)
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby (Fiddle de biblioteca estándar sin dependencias en bindings/ruby)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (módulo cgo en bindings/go)
c, err := lexcount.Open("gpt-4o", "", true)
defer c.Close()
tokens, err := c.TextTokens("hello world") // 2
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # genera dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # genera dist/lexcount-wasm-slim-2.0.0.tgz (sin tablas OpenAI integradas)
```

WASM expone los tokenizadores integrados, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, lotes, fragmentación, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, comprobaciones de contexto/costo, conteo de cabeceras de imagen/audio/video y todos los adaptadores de solicitudes estructuradas. Consulta [Guía de funciones — WebAssembly](../application.md#webassembly).

## CLI y caché de tokenizadores sin conexión

```sh
cargo install --path . --locked --features cli,parallel

# Descargar, verificar, limpiar o empaquetar artefactos verificados (usa --cache, LEXCOUNT_CACHE o el directorio de caché del SO)
lexcount cache install Qwen/Qwen3-8B                               # usa HF_TOKEN si está definido para repos restringidos
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# Inspeccionar modelos, contar texto/repositorios, presupuestar/fragmentar, estimar, perfilar, cotizar y comparar
lexcount info gpt-4o                                               # límites, capacidades y tarifas del modelo
lexcount -q text gpt-4o "hello world"                              # solo el conteo (`2`) para scripts de shell
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # autodetecta JSON canónico, OpenAI, Anthropic o Gemini
lexcount token-spans gpt-4o "hello world"                          # rangos exactos de bytes UTF-8 por token
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # tarifas directas por banderas (o JSON por stdin)
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200 --override-model
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
lexcount context gpt-4o 120000 4096
lexcount audio-file gpt-realtime-2.1 clip.flac input --allow-resample
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

## Para agentes de IA y automatización

- Lee [llms.txt](../../llms.txt) para obtener un índice compacto y legible por máquina de cada API, invariante, binding y comando CLI.
- Lee [AGENTS.md](../../AGENTS.md) antes de modificar el código, añadir modelos o ampliar la ABI C y sus bindings.

## Pruebas y verificación

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # incluye barrido exhaustivo de Claude con 39,850 entradas
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[Verificación de lanzamientos](../verification.md) · [Arquitectura](../architecture.md) · [Historial de cambios](../../CHANGELOG.md) · [Contribuir](../../CONTRIBUTING.md) · [Seguridad](../../SECURITY.md) · [Licencia](../../LICENSE) · [Avisos](../../NOTICE)
