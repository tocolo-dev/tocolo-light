# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · **Español** · [Français](README.fr.md) · [한국어](README.ko.md)

Lexcount es una biblioteca en Rust puro bajo licencia MIT para **conteo de tokens sin conexión y consciente del modelo, presupuestación de solicitudes, perfilado de prompts y estimación de costos**. Los consumidores de Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go y WebAssembly comparten el mismo núcleo compilado. El conteo realiza **cero llamadas de red** y no requiere claves API, CMake, compiladores C++ ni pesos de modelos.

El catálogo cubre **455 identificadores de modelos** y **185 artefactos de tokenizador fijados con SHA-256** de OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI y modelos de voz/embeddings—incluyendo **155 perfiles de imagen, 98 de audio, 73 de PDF, 120 plantillas de chat verificadas y 247 modelos con tarifas (42 con tramos de contexto largo)**. Cada conteo informa explícitamente `quality` (`exact`, `formula` o `estimate`) y `method`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount Dual-Path Architecture" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **Navegación rápida**: [Catálogo de modelos](../models.md) · [Precisión y cobertura](../coverage.md) · [Guía de funciones](../application.md) · [Arquitectura](../architecture.md) · [Para agentes de IA (`llms.txt`)](../../llms.txt) · [Guía de agentes y colaboradores (`AGENTS.md`)](../../AGENTS.md)

## Capacidades principales

- **Motores nativos 100% en Rust puro**: Compilación por defecto sin CMake que cubre `o200k_base`/`cl100k_base` integrados, Hugging Face `tokenizer.json` en Rust puro (ByteLevel BPE, Metaspace BPE, WordPiece y Unigram en los 160 repositorios fijados), SentencePiece en Rust puro, Tekken/tiktoken BPE, DFA reconstruido de Claude, Gemini 4, Grok, Kimi, DashScope e Inkling H200K—además de `Counter::from_tokenizer_bytes` para tokenizadores privados o personalizados.
- **Doble vía de rendimiento (exacto multi-GB/s + muestreo universal con halo de 32 B y lectura directa `pread`)**: El conteo exacto escala suavemente en núcleos asimétricos (**0.8–6.9 GB/s** en 16 MB; **2.5×–42×** más rápido en 1 núcleo y **30×–286×** en 18 núcleos frente a `encode_fast` de Hugging Face `tokenizers`, y **4×–26×** en lotes paralelos de 1,024 documentos). Para documentos y archivos masivos, `estimate_sampled` y `estimate_file_sampled` (`pread`/`seek_read` seguro sin cargar archivos de GB en RAM) combinan halo contextual de 32 bytes con intervalos de confianza del 95% (`lower_bound_95` / `upper_bound_95`), logrando **83–337 GB/s** con **0.01%–0.03%** de error real en los 6 motores en 16 MB (~32 KB leídos) y **142–311 GB/s** en archivos de 512 MB en disco (~1 MB RAM). `check_context_sampled` escala automáticamente a conteo exacto solo cerca del límite de contexto.
- **Control de tokens especiales y caché de prompts**: `text_with_special` permite elegir entre `default`, `ordinary_only` y `allow_all`, y el adaptador de Anthropic Messages rastrea puntos `cache_control` en `cached_input_tokens`.
- **Solicitudes estructuradas, perfilado y comparación**: `Request` / `RequestCount` canónico con desglose por partida (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`, `warnings`), atribución de tokens y costo por sección con `profile_request`, comparación multi-modelo con `compare`, y adaptadores para **OpenAI Chat Completions y Responses**, **Anthropic Messages**, **Google Gemini `generateContent`** y plantillas multi-turno abiertas.
- **Presupuestación, fragmentación, recorte, rangos y streaming**: `text_batch` paralelo, `fits()` con cortocircuito O(1), `truncate()` en una sola pasada, rangos exactos UTF-8 con `token_spans()`, `chunk_with()` con solapamiento y límites semánticos, `trim_request()` respetando pares de herramientas, `BatchPlanner` con límite de costo, `ModelLimits::check()` y `StreamCounter` incremental O(N) para deltas SSE en vivo.
- **Análisis de costos sin conexión personalizable**: `PriceSheet` con aritmética entera exacta en billonésimas de dólar, hojas personalizadas/combinadas, descuentos por lotes y tramos de contexto largo.
- **Entradas multimodales y conteo de repositorios**: Dimensiones/cabeceras de imagen (bytes y archivos), PDF nativos (con alertas de PDF escaneado), lectura de cabeceras PCM/WAV/FLAC/OGG-Opus/MP3 (con remuestreo opcional), estimación de fotogramas de video y conteo paralelo de directorios respetando `.gitignore` (`lexcount count-dir`, con `--sampled` para archivos grandes).
- **Resolución inteligente de alias**: Resuelve IDs exactos, coincidencias sin distinguir mayúsculas, prefijos de pasarela/proveedor (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`) y instantáneas fechadas (degradando automáticamente a `estimate` si hay respaldo).

## Inicio rápido en Rust

```toml
[dependencies]
lexcount = "2.0" # Desde un clon local: lexcount = { path = "../lexcount" }
# Características opcionales: cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# Compilación mínima sin sistema de archivos: default-features = false, features = ["bundled-openai", "portable-spm"]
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

    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

## Enlaces multilenguaje

Todos los enlaces nativos utilizan la misma ABI C versionada (`lexcount_v2_*`, definida en [bindings/include/lexcount.h](../../bindings/include/lexcount.h)). Compila la biblioteca compartida con `cargo build --release --locked --features ffi,parallel --lib`.

### Python y Node.js / TypeScript

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "hola mundo"])
    spans = model.token_spans("hello world")
    profile = model.profile_request({
        "system": [{"type": "text", "text": "Sé breve."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hola"}]}],
    })
    print(counts, spans, profile["total"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Hola mundo"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  console.log(counter.textBatch(["hello world", "hola mundo"]));
  console.log(counter.tokenSpans("hello world"));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Hola mundo"));
} finally {
  counter.close();
}
```

Python y Node también incluyen provisión de caché sin dependencias externas (`lexcount.cache` y `lexcount-native/cache`), tipado completo ([Python `.pyi`](../../bindings/python/lexcount/__init__.pyi), [TypeScript `.d.ts`](../../bindings/node/index.d.ts)) y carga de tokenizadores locales.

### C, C++17, Swift, Ruby y Go

| Lenguaje | Punto de entrada | Descripción |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | ABI C `lexcount_v2_*` directa con `lexcount_v2_free` |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | Encabezado RAII sin compilación adicional (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | Paquete SwiftPM (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | Envoltorio `Fiddle` sin gemas externas (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | Módulo cgo idiomático (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # genera dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # genera dist/lexcount-wasm-slim-2.0.0.tgz (sin tablas OpenAI integradas)
```

Consulta [Guía de funciones — WebAssembly](../application.md#webassembly).

## CLI y caché de tokenizadores sin conexión

```sh
cargo install --path . --locked --features cli,parallel

lexcount --cache ./tokenizers cache install Qwen/Qwen3-8B
lexcount --cache ./tokenizers cache verify
lexcount --cache ./tokenizers cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

lexcount count-dir gpt-4o ./src --top 10 --table
lexcount profile gpt-4o --table < request.json
lexcount token-spans gpt-4o "hello world"
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
```

## Rendimiento (Apple Silicon de 18 núcleos, `--release --features parallel`)

Reproducible con `cargo run --release --features parallel --example bench_suite`:

| Modelo / Motor | Latencia 82 B | Rendimiento 1 MB | Rendimiento 16.6 MB |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (`tokenizer.json` BPE nativo) | 0.20 µs | 2.78 GiB/s | **6.09 GB/s** |
| `Llama-3.3-70B` (`tokenizer.json` BPE nativo) | 0.19 µs | 2.65 GiB/s | **5.87 GB/s** |
| `gpt-4o` (`o200k_base` integrado) | 0.21 µs | 3.02 GiB/s | **5.04 GB/s** |
| `text-embedding-3-small` (`cl100k_base` integrado) | 0.17 µs | 3.37 GiB/s | **4.99 GB/s** |
| `DeepSeek-V4.1-Flash` (BPE nativo en 3 etapas) | 0.26 µs | 2.55 GiB/s | **4.56 GB/s** |
| `bge-large-en-v1.5` (WordPiece nativo) | 0.55 µs | 2.34 GiB/s | **3.67 GB/s** |
| `claude-opus-5-5` (DFA reconstruido) | 0.58 µs | 2.50 GiB/s | **3.52 GB/s** |
| `gemma-4-12B-it` (Metaspace BPE nativo) | 0.42 µs | 1.81 GiB/s | **2.17 GB/s** |
| `Amazon-FMR/Ergo` (Metaspace BPE nativo) | 0.47 µs | 1.45 GiB/s | **1.97 GB/s** |
| `gemini-2.5-pro` (SentencePiece BPE en Rust puro) | 0.63 µs | 1.05 GiB/s | **1.38 GB/s** |
| `bge-m3` (Unigram Viterbi nativo) | 1.10 µs | 550 MiB/s | **>650 MB/s** |

## Para agentes de IA y automatización

- Lee [llms.txt](../../llms.txt) para obtener un índice compacto y legible por máquina de cada API, invariante y comando CLI.
- Lee [AGENTS.md](../../AGENTS.md) antes de modificar el código, añadir modelos o ampliar la ABI C y sus enlaces.

[Verificación de lanzamientos](../verification.md) · [Arquitectura](../architecture.md) · [Historial de cambios](../../CHANGELOG.md) · [Contribuir](../../CONTRIBUTING.md) · [Seguridad](../../SECURITY.md) · [Licencia](../../LICENSE) · [Avisos](../../NOTICE)
