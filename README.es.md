# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

Estimación rápida y sin conexión de tokens para texto UTF-8, listas de mensajes de chat y metadatos multimodales. El núcleo en Rust tiene **cero dependencias en tiempo de ejecución**, compila con `#![no_std]` y `#![forbid(unsafe_code)]`, no realiza asignaciones en el heap por conteo y no requiere archivos de tokenizador ni acceso a red.

Tocolo Light se ubica en el punto óptimo entre un tokenizador BPE completo y `chars / 4`: es **17×–191× más rápido** que la tokenización exacta con **1.3%–2.6% de error (WAPE)** en las 26 familias de modelos, y **7.56%** (19 exactas) / **8.89% WAPE** (todas las 26) sin argumentos mediante `Universal` (frente al **34.20%** de `chars / 4`).

### De un vistazo

| Enfoque | WAPE cotidiano | WAPE largo | Latencia (largo) | Modelos cerrados frontera |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | Solo heurística aproximada |
| **`tocolo-light` (`Universal` sin argumentos)** | **8.89%** (19 exactas: 7.56%) | **16.76%** | **3.62 µs** | Mediana de 10 frontera (`192 KiB` gz edge WASM) |
| **`tocolo-light` (por modelo, ej. `"claude"`)** | **2.59%** | **1.90%** | **3.64 µs** | **Las 26 familias (incl. 7 proxy cerrados)** |
| BPE exacto (ej. `tiktoken` / `tocolo`) | 0.0% (vocabs públicas) | 0.0% (vocabs públicas) | ~695 µs | Solo vocabularios públicos |

## Características principales

- **Reemplazo directo de `chars / 4`**: llama a `tokens(text)` sin argumentos para estimar contra la mediana de 10 modelos frontera (`Universal`).
- **26 familias de modelos + alias cortos**: acepta IDs completos, alias de una palabra (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`, `"qwen"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"`, `"cohere"`) y resolución flexible con respaldo automático a `universal` (`for_model` / `--loose`).
- **Tamaño compacto y WASM síncrono / edge**: crate de Rust de **`3.5 MiB`** comprimido; WASM completo con las 26 familias + `Universal` de **`7.09 MiB`** (por debajo del límite síncrono de 8 MiB de V8); y paquete edge **`tocolo-light/universal`** de **`314.4 KiB` (`194.0 KiB` gz9)**. El entorno debe permitir la compilación de WebAssembly en tiempo de ejecución.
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

## Comparación en (`policy19`)

El conjunto de referencia fijo cubre 19 tokenizadores exactos y 7 aproximaciones. En textos largos, 6 de 7 aproximaciones tuvieron un WAPE inferior al 5%. El tiempo se midió en un M5 Max.

| Conjunto | WAPE (19 exactas) | WAPE (7 proxy) | Primera pasada | Caliente | Aceleración vs exacto |
| --- | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday` (13,169 textos, `Selective`) | **2.59%** | **2.53%** | 329 ns | 270 ns | **17.0× – 18.6×** |
| `policy19/everyday` (`Universal` sin argumentos) | **7.56%** (26 fam.: **8.89%**) | **12.27%** | 223 ns | 191 ns | **~25×** |
| `policy19/longform` (309 docs, `Selective`) | **1.90%** | **1.96%** | 4.17 µs | 3.64 µs | **170.7× – 190.6×** |
| Agentes `fresh` / `shapes` / `confirm` | **1.38%** / **1.33%** / **1.33%** | — | — | — | — |

> Nota: todos los conteos son estimaciones sin conexión. Para límites estrictos de contexto o facturación, utiliza el tokenizador exacto del modelo objetivo.

Consulta [README.md](README.md), [docs/bindings.md](docs/bindings.md) (10 lenguajes) y [docs/models.md](docs/models.md) para la documentación completa.
