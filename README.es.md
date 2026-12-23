# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

Estimación rápida y sin conexión de tokens para texto UTF-8, listas de mensajes de chat y metadatos multimodales. El núcleo en Rust tiene **cero dependencias en tiempo de ejecución**, compila con `#![no_std]` y `#![forbid(unsafe_code)]`, no realiza asignaciones en el heap por conteo y no requiere archivos de tokenizador ni acceso a red.

En las pruebas locales con `policy19`, al elegir la familia del modelo, el error absoluto ponderado (WAPE) fue del **2.58%** en textos cotidianos y del **1.92%** en documentos largos. Las cifras combinan 19 referencias exactas y 7 aproximaciones. Sin indicar el modelo, `Universal` obtuvo un **8.89%** en textos cotidianos. En ese mismo conjunto, dividir el número de caracteres entre cuatro dio un **34.20%**.

### De un vistazo

| Enfoque | WAPE cotidiano | WAPE largo | Latencia (largo) | Modelos cerrados frontera |
| --- | ---: | ---: | ---: | --- |
| `chars / 4` | 34.2% | 63.4% | ~2 µs | Solo heurística aproximada |
| **`tocolo-light` (`Universal` sin argumentos)** | **8.89%** (19 exactas: 7.56%) | **16.76%** | **3.62 µs** | Mediana de 10 frontera (`195.2 KiB` gz edge WASM) |
| **`tocolo-light` (por modelo, ej. `"claude"`)** | **2.58%** | **1.92%** | **3.64 µs** | **Las 26 familias (incl. 7 proxy cerrados)** |
| BPE exacto (ej. `tiktoken` / `tocolo`) | 0.0% (vocabs públicas) | 0.0% (vocabs públicas) | ~695 µs | Solo vocabularios públicos |

## Características principales

- **Reemplazo directo de `chars / 4`**: llama a `tokens(text)` sin argumentos para estimar contra la mediana de 10 modelos frontera (`Universal`).
- **26 familias de modelos + alias cortos**: acepta IDs completos, alias de una palabra (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`, `"qwen"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"`, `"cohere"`) y resolución flexible con respaldo automático a `universal` (`for_model` / `--loose`).
- El paquete comprimido de Rust ocupa **3.5 MiB**. El módulo WebAssembly completo ocupa **7.10 MiB** y el de `tocolo-light/universal`, **317.0 KiB** (**195.2 KiB** con gzip de nivel 9). El entorno debe permitir la compilación síncrona de WebAssembly.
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

> Todos los resultados son estimaciones. Para respetar un límite estricto, verifica la solicitud completa con el contador del proveedor o con el tokenizador exacto y la plantilla correspondientes. En una prueba con 80 límites distintos, volver a contar los casos situados a un 5% del límite en ambos sentidos dejó pasar 53 casos que lo superaban. Para la facturación, consulta el uso registrado por el proveedor.

Consulta [README.md](README.md), [docs/bindings.md](docs/bindings.md) (10 lenguajes) y [docs/models.md](docs/models.md) para la documentación completa.
