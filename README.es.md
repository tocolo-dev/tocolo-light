# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

Estimación rápida y sin conexión de tokens para texto UTF-8, listas de mensajes de chat y metadatos multimodales. El núcleo en Rust tiene **cero dependencias en tiempo de ejecución**, compila con `#![no_std]` y `#![forbid(unsafe_code)]`, no realiza asignaciones en el heap por conteo y no requiere archivos de tokenizador ni acceso a red.

Tocolo Light se ubica en el punto óptimo entre un tokenizador BPE completo y `chars / 4`: es **19×–337× más rápido** que la tokenización exacta con **1.2%–2.8% de error (WAPE)** en las 26 familias de modelos, y **8.87% WAPE** sin argumentos mediante `Universal` (frente al **34.20%** de `chars / 4`).

## Características principales

- **Reemplazo directo de `chars / 4`**: llama a `tokens(text)` sin argumentos para estimar contra la mediana de 10 modelos frontera (`Universal`).
- **26 familias de modelos + alias cortos**: acepta IDs completos, alias de una palabra (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`, `"qwen"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"`, `"cohere"`) y resolución flexible con respaldo automático a `universal` (`for_model` / `--loose`).
- **Tamaño compacto y WASM síncrono / edge**: crate de Rust de **`3.8 MiB`** comprimido; WASM completo con las 26 familias + `Universal` de **`7.21 MiB`** (por debajo del límite síncrono de 8 MiB de V8); y paquete edge **`tocolo-light/universal`** de **`813.5 KiB` (`671.8 KiB` gz, arranque en frío de `7.73 ms`)** apto para el nivel gratuito de Cloudflare Workers (1 MiB).
- **Primitivas O(1) para agentes y RAG**:
  - `Stream` (40 B), `ByteStream` y **`Stream::resume`** en O(1) (**1.7 ns** sobre 53 KiB; Python `abi3`: **234 ns** por `tokens`, **0.13 ms** por lote de 1,000).
  - `Fragment` (monoide asociativo de 64 B): `join` en **25.0 ns**, `averaged_tokens` en **26.8 ns** y `splice` de 53 KiB en **64.1 ns**.
  - Truncado y fragmentación RAG con solapamiento y límites (`char` / `word` / `line` / `paragraph`), más `tokens_range` de una sola pasada sobre 11 perfiles.
- **Chat, esquemas de herramientas, ventana deslizante y multimedia**: `chat_tokens`, `tools_tokens`, `fit_messages` en O(N) y cálculo de imagen, audio y video en 5–10 ns por metadatos (`MediaEstimator` / `media::Profile`).

## Inicio rápido

### Rust

```rust
use tocolo_light::{Estimator, Message, media, tokens};

let quick = tokens("¡Hola, mundo! Hello world");
let est = Estimator::new("claude")?;
let n = est.tokens("Estimación rápida de tokens sin conexión.");
let chat = est.chat_tokens([
    Message::new("system", "Responde de forma concisa."),
    Message::new("user", "¿Qué es la tokenización BPE?"),
]);
let img = media::Profile::new("gpt-6-astra")?
    .count(media::Part::Image { width: 2048, height: 2048, detail: media::Detail::High })?;
```

### Python

```python
import tocolo_light as tl

print(tl.tokens("¡Hola, mundo!"))                             # Universal sin argumentos
est = tl.Estimator("claude")                                  # Alias corto
print(est.truncate("Documento largo en español...", 512))     # Truncado O(budget)
print(est.chat_tokens([{"role": "user", "content": "Hola"}]))
print(tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").total)
```

### JavaScript / TypeScript (síncrono en Node y navegadores)

```js
import { Estimator, MediaEstimator, tokens } from "tocolo-light";

console.log(tokens("¡Hola, mundo!"));
const est = new Estimator("gpt-4o");
console.log(est.chatTokens([{ role: "user", content: "Resume este texto" }]));
```

### CLI

```sh
tocolo-light '¡Hola, mundo!'
tocolo-light --dir src --top 10 -m claude
tocolo-light --chunks 256 --overlap 32 --split word --file README.md
tocolo-light --compare --file prompt.md
tocolo-light --chat -m claude --json --file request.json
```

## Benchmarks independientes (`policy19`)

Medidos en Apple Silicon frente a `tocolo v2.1.0` (las 26 familias mantienen WAPE `< 5%` en texto cotidiano y largo):

| Conjunto | WAPE (19 exactas) | WAPE (7 proxy) | Primera pasada | Caliente | Aceleración vs exacto |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday` (13,169 textos, `Selective`) | **2.76%** | **2.71%** | 284 ns | 258 ns | **19.4× – 21.1×** |
| `policy19/everyday` (`Universal` sin argumentos) | **8.87%** (`chars/4`: 34.2%) | **9.66%** | 283 ns | 255 ns | **~20×** |
| `policy19/longform` (309 docs, `Selective`) | **2.18%** | **1.66%** | 2.69 µs | 2.36 µs | **286× – 337×** |
| Agente `coding/rec` / `search/rec` | **1.31%** / **1.22%** | — | 3.58 / 10.7 µs | 3.03 / 9.50 µs | **65× – 203×** |

> Nota: todos los conteos son estimaciones sin conexión. Para límites estrictos de contexto o facturación, utiliza el tokenizador exacto del modelo objetivo.

Consulta [README.md](README.md), [docs/bindings.md](docs/bindings.md) (10 lenguajes) y [docs/models.md](docs/models.md) para la documentación completa.
