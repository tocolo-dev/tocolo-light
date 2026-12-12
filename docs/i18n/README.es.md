# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · **Español** · [Français](README.fr.md) · [한국어](README.ko.md)

Tocolo (pronunciado «toko-lo», de *Token Counting Locally*) cuenta o estima los tokens en tu equipo. Antes de enviar una solicitud a un LLM, puedes comprobar si cabe en la ventana de contexto y estimar su coste. También puedes dividir documentos para generar embeddings. La biblioteca de Rust, la CLI y las interfaces para otros lenguajes comparten el mismo motor. El recuento funciona sin conexión, sin claves de API y sin los pesos del modelo.

El [catálogo](../models.md) incluye **770 identificadores de modelo**, contando los alias. Para texto sin formato, 42 permiten un recuento exacto con las codificaciones incluidas y otros 476 al instalar el tokenizador correspondiente. Para los 252 restantes, Tocolo ofrece una estimación. [Cómo medimos la cobertura](../coverage.md)

## Prueba en la raíz del repositorio · resultado esperado `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

Si el directorio `tocolo` está junto al de tu proyecto, añade esta dependencia a `Cargo.toml`. Reutiliza el contador entre llamadas. Los intervalos de bytes que devuelve `token_spans` pueden empezar o terminar en medio de un carácter UTF-8.

```toml
[dependencies]
tocolo = { path = "../tocolo" }
```

```rust
use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[Compila e instala el paquete wheel](../examples.md#python--nodejs--typescript). Prueba el recuento de varios textos y consulta el desglose de una solicitud estructurada.

```python
from tocolo import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**Abre un contador por modelo y reutilízalo entre solicitudes.** Si [instalas un tokenizador](../application.md#install-a-tokenizer), indica la ruta de la caché al abrir el contador. Ciérralo al salir de la aplicación. Un [grupo de contadores](../application.md#counter-lifetime) permite compartir los datos del tokenizador entre modelos.

Al editar un documento, pasa cada versión completa a [`counter.recount(text)`](../application.md#edited-documents). Si el tokenizador lo permite, se aprovecha el recuento de los fragmentos sin cambios. El contador puede conservar el texto anterior. Usa un contador distinto para cada documento o cliente. [Versiones y métodos por lenguaje](../bindings.md)

[Migración desde Lexcount](../migration.md)

## Cómo interpretar el resultado

- `exact` — El recuento coincide con el del tokenizador local elegido.
- `formula` — El recuento sigue una regla del modelo. El campo `unit` indica qué se cuenta, por ejemplo, tokens, posiciones del codificador o tramas del códec.
- `estimate` — Tocolo estima el total mediante una reconstrucción, un tokenizador alternativo, un muestreo o una regla de respaldo.

Consulta `quality` y `method` en el resultado de `text()`. `text_batch()` solo devuelve números enteros. Para rechazar las estimaciones de texto sin formato, usa `exact_text: true` en Rust o `exact_text=True` en Python. El formato del chat, las herramientas y los archivos multimedia pueden afectar al total que indique el proveedor. Si tu modelo no figura en el catálogo, [carga tu propio tokenizador](../application.md#bring-your-own-tokenizer).

## Más información

- [Ejemplos para Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly y la CLI](../examples.md)
- [Solicitudes, procesamiento por lotes, división de documentos y precios](../application.md) · [Reordenación de resultados](../application.md#reranking)
- [Límites de los modelos de embeddings, imágenes, PDF, audio y vídeo](../multimodal.md)
- [Estudio de tokenizadores de modelos coreanos](../studies/korean-tokenizers.md) · [한국어 사용 가이드](korean.md)
- [Comparativa de rendimiento en Python con tiktoken y Hugging Face](../benchmarks.md) · [Verificación](../verification.md) · [Cómo contribuir](../../CONTRIBUTING.md) · [Licencia MIT](../../LICENSE)
