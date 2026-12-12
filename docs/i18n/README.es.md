# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · **Español** · [Français](README.fr.md) · [한국어](README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 463 IDs · 192 Pins](https://img.shields.io/badge/catalog-463%20IDs%20%C2%B7%20192%20pins-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** cuenta tokens, comprueba los límites de contexto y estima costos en tu equipo. La biblioteca y la CLI usan el mismo núcleo en Rust. El conteo funciona sin conexión, claves de API ni pesos del modelo. Algunos modelos requieren instalar por separado un archivo del tokenizador.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Arquitectura de doble vía de Lexcount" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **Navegación rápida**: [Catálogo de modelos](../models.md) · [Precisión y cobertura](../coverage.md) · [Guía de funciones](../application.md) · [Arquitectura](../architecture.md) · [Para agentes de IA (`llms.txt`)](../../llms.txt) · [Guía de colaboradores y agentes (`AGENTS.md`)](../../AGENTS.md)

## Cómo elegir el método de conteo

Para texto sin formato, consulta los campos `quality` y `method` de `text()`. El catálogo incluye alias y modelos alojados que comparten tokenizadores. Con `exact_text: true` se rechazan las estimaciones del texto sin formato. La estructura de la solicitud y el contenido multimedia aún pueden requerir estimaciones.

`exact` mide el texto con la codificación local seleccionada. `formula` aplica una regla documentada, como el cálculo de parches de imagen. `estimate` indica una aproximación, por ejemplo con un tokenizador reconstruido o sustituto. El proveedor puede facturar una cantidad distinta incluso si el conteo del texto es exacto.

- **Entrada completa.** Usa `text()` para una cadena o `count_request()` para una solicitud estructurada. Con la codificación incluida para `gpt-4o`, `hello world` ocupa dos tokens antes de añadir el formato del chat. Lexcount devuelve conteos y, si el método lo permite, rangos de bytes. Para obtener los identificadores del vocabulario, usa un codificador como `tiktoken` o `tokenizers` de Hugging Face.
- **Archivos grandes.** `estimate_sampled()` y `estimate_file_sampled()` examinan fragmentos de la entrada. El objetivo predeterminado del 1 % orienta el muestreo. El error real puede ser mayor, sobre todo si un fragmento corto concentra muchos tokens. Para comprobar un límite, usa `check_context_sampled()` y consulta `provisional`. Usa `check_context_sampled_provisional()` o `count-dir --provisional-budget` solo si puedes aceptar decisiones estadísticas.

El catálogo integrado (**instantánea de diciembre de 2026**: `models.dev` + revisiones de origen fijadas con SHA-256) cubre **463 identificadores de modelos** y **192 artefactos de tokenizador fijados** de OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Voyage, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI y checkpoints de voz/embeddings—incluyendo **205 perfiles de imagen, 103 de audio, 89 de PDF, 120 plantillas de chat verificadas y 248 modelos con tarifas (43 con tramos de contexto largo)**.

## Capacidades principales

- La compilación predeterminada de Rust incluye `o200k_base` y `cl100k_base` y admite las 160 entradas de `tokenizer.json` fijadas sin necesidad de CMake. Carga tokenizadores privados con `Counter::from_tokenizer_bytes` y elige cómo tratar los marcadores registrados con `text_with_special`.
- **Solicitudes estructuradas, caché de prompts, perfilado y comparación**: `Request` / `RequestCount` canónico con desglose por partida `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) más los campos de nivel superior `cached_input_tokens` y `warnings`, atribución de tokens y costo por sección con `profile_request`, comparación multi-modelo con `lexcount compare`, y adaptadores para **OpenAI Chat Completions y Responses**, **Anthropic Messages** (con seguimiento de puntos de corte `cache_control`), **Google Gemini `generateContent`** y plantillas de chat multi-turno abiertas. *(Nota: los campos `reasoning_content` con contenido se incluyen en el conteo de mensajes.)*
- Usa `fits()` y `truncate()` para limitar el texto, `chunk_with()` para crear fragmentos superpuestos, `trim_request()` para recortar conversaciones y `BatchPlanner` para planificar lotes. Un token puede dividir un carácter UTF-8. Interpreta los rangos de `token_spans()` como posiciones en bytes.
- **Análisis de costos sin conexión personalizable**: `PriceSheet` con aritmética entera exacta en billonésimas de dólar (10⁻¹² USD), compatible con instantáneas integradas, hojas personalizadas/combinadas, descuentos por lotes y tramos de contexto largo.
- Para las imágenes, indica las dimensiones o usa `image_bytes()`. Según el modelo, el cálculo de PDF tiene en cuenta el número de páginas o suma al texto extraído una asignación visual. `scanned_warning` indica que no se extrajo texto. Lexcount no realiza OCR.
- Para el audio, indica el número de tramas PCM y la frecuencia de muestreo o proporciona datos WAV, FLAC, Ogg Opus o MP3. `--allow-resample` estima cuántas tramas habría a la frecuencia requerida. Comprueba `unit` antes de comparar resultados. Las posiciones del codificador y las tramas del códec pueden diferir de los tokens facturables.
- Para el [video](../application.md#choosing-a-video-rule), indica la duración en milisegundos y los parámetros de fotograma que requiera el modelo. Lexcount no abre archivos de video. Consulta `capabilities.video` para saber si hay una regla específica. Poder estimar los tokens por fotograma no implica que el modelo admita video de forma nativa.
- `lexcount count-dir` procesa los archivos en paralelo y respeta `.gitignore`. Usa `--sampled` para archivos grandes.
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
    <img alt="Rendimiento de Lexcount con entradas completas y con muestreo" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> Las entradas de 16 MB repiten texto y código. La prueba con 1 MiB de código Rust usa texto sin repetir. Los tiempos de entrada completa incluyen estimadores locales como el de Claude. El rendimiento del muestreo se calcula dividiendo el tamaño total de la entrada por el tiempo transcurrido. El error se mide respecto al conteo local completo. El intervalo nominal del 95 % solo refleja la incertidumbre del muestreo. La comparación con Hugging Face usa `encode_fast(text, false).len()` o `encode_batch_fast(..., false)` en tokenizadores equivalentes.
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>Resultados de rendimiento y errores de muestreo</strong></summary>

### Rendimiento con la entrada completa (GB/s decimales)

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
| `text_batch` (1,024 docs, `rayon`) | 0.18–0.25 ms | ~4.0–5.5M docs/s |
| `fits()` cortocircuito O(1) (265 KB) | <0.001 µs | Omite la tokenización mediante cotas de longitud |
| `truncate()` con sugerencia de prefijo en una pasada (265 KB → 128 tok) | 4.88–5.38 µs | Sin decodificar todo el documento |
| `chunk_with()` (271 KB → párrafos de 512 tok) | 1.01–3.27 ms | Fragmentador `token_spans` O(N) en una pasada |
| `trim_request()` (120 turnos, 12.9k → 4.3k tok) | 0.34–0.40 ms | Búsqueda exacta guiada por estimación, segura con pares de herramientas |
| `StreamCounter` (200 deltas SSE) | 0.08–0.09 ms | Reanálisis incremental de fronteras |

Las [tablas en inglés](../../README.md#benchmarks) incluyen todas las mediciones de planificación y procesamiento de flujos.

### Muestreo estratificado y lectura en disco

| Modelo | Entrada completa (16 MB) | `estimate_sampled` (16 MB RAM, 32 KB leídos) | Error real (IC 95%) | Error en corpus real de repo 5.09 MB | Disco heterogéneo 512 MB (`pread`, ~1 MB RAM) |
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

Python y Node pueden descargar los archivos del tokenizador durante la preparación. Consulta las definiciones de tipos. [Python `.pyi`](../../bindings/python/lexcount/__init__.pyi) · [TypeScript `.d.ts`](../../bindings/node/index.d.ts)

```python
from lexcount import cache
cache.install("Qwen/Qwen3-8B", "./tokenizers")
```

```js
import { installTokenizer } from "lexcount-native/cache";
await installTokenizer("Qwen/Qwen3-8B", "./tokenizers");
```

Para tokenizadores locales, usa `Counter.from_tokenizer_file` en Python y `Counter.fromTokenizerFile` en Node.

### C, C++17, Swift, Ruby y Go

| Lenguaje | Punto de entrada | Ejemplo |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | Libera las cadenas JSON devueltas con `lexcount_v2_free` y los arreglos de `uint64_t` asignados por la biblioteca con `lexcount_v2_free_u64_array`. Una vez terminadas todas las llamadas, usa `lexcount_v2_close` una sola vez por contador. |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | Wrapper RAII solo cabecera (header-only) (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | Paquete SwiftPM (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | Wrapper con la gema `Fiddle` (`Lexcount::Counter.open`) |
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
# Ruby (bindings/ruby, requiere la gema fiddle)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (módulo cgo en bindings/go)
package main

import (
    "fmt"
    "log"

    lexcount "github.com/lexcount/lexcount/bindings/go/v2"
)

func main() {
    c, err := lexcount.Open("gpt-4o", "", true)
    if err != nil {
        log.Print(err)
        return
    }
    defer c.Close()
    tokens, err := c.TextTokens("hello world")
    if err != nil {
        log.Print(err)
        return
    }
    fmt.Println(tokens) // 2
}
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # genera dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # genera dist/lexcount-wasm-slim-2.0.0.tgz (sin tablas OpenAI integradas)
```

WASM expone los tokenizadores integrados, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, lotes, fragmentación, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, comprobaciones de contexto/costo, `imageBytesJson` y `audioBytesJson` para datos codificados, `videoJson` para metadatos de video y todos los adaptadores de solicitudes estructuradas. Consulta [Guía de funciones — WebAssembly](../application.md#webassembly). Los paquetes `wasm` y `wasm-slim` no incluyen el análisis de PDF.

## CLI y caché de tokenizadores sin conexión

```sh
cargo install --path . --locked --features cli,parallel

# Descargar, verificar, limpiar o empaquetar artefactos verificados (usa --cache, LEXCOUNT_CACHE o el directorio de caché del SO)
lexcount cache install Qwen/Qwen3-8B                               # usa HF_TOKEN si está definido para repos restringidos
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune --dry-run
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
lexcount dimensions gpt-4o 1024 768 --detail low
lexcount pdf claude-sonnet-4-6 tests/fixtures/two-pages.pdf
lexcount audio-file gpt-realtime-2.1 tests/fixtures/silence.wav input --allow-resample
lexcount video gpt-6.3-astra 2000 --fps 2 --width 768 --height 432 --detail original
lexcount audio gpt-6.3-astra 96000 48000 input
lexcount video amazon.nova-lite-v1:0 30000
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

Los ejemplos de Astra corresponden a una lectura de dos segundos antes de la compresión del video. Se estiman 1616 tokens de contexto para los fotogramas y 20 para el audio. El audio equivale a 40 unidades de entrada facturables. Consulta el [ejemplo de precios de Astra](../application.md#gpt-63-astra-video-reads).

`lexcount cache prune --dry-run` muestra los archivos SHA-256 dañados o huérfanos y los archivos temporales obsoletos que se eliminarían. Omite `--dry-run` para eliminarlos. Se conservan los demás archivos y los directorios que contienen datos.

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
