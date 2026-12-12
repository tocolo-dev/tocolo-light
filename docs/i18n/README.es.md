# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · **Español** · [Français](README.fr.md) · [한국어](README.ko.md)

Tocolo (se pronuncia «toko-lo») toma su nombre de *Token Counting Locally*. Cuenta tokens en tu equipo para que puedas comprobar si una solicitud cabe en la ventana de contexto, dividir documentos para generar embeddings o estimar el coste antes del envío. La biblioteca de Rust, la CLI y las interfaces para otros lenguajes comparten el mismo motor. No necesitas una clave de API ni los pesos del modelo.

El [catálogo](../models.md) incluye **504 identificadores de modelo**, con sus alias. Para texto sin formato, el recuento es exacto en 39 casos con las codificaciones incluidas y en otros 238 al instalar el tokenizador correspondiente. En los 227 restantes se obtiene una estimación. [Cómo medimos la cobertura](../coverage.md)

## Prueba desde la raíz del repositorio · resultado esperado `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

Si el directorio `tocolo` está junto al de tu proyecto, añade esta dependencia. Reutiliza el contador entre llamadas. Los intervalos de bytes que devuelve `token_spans` pueden empezar o terminar en medio de un carácter UTF-8.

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

[Compila e instala el paquete wheel](../examples.md#python--nodejs--typescript) y compara el recuento de texto sin formato con el de una solicitud estructurada.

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

**En tu aplicación, abre un contador por modelo.** Reutilízalo entre solicitudes y ciérralo al salir de la aplicación. Un [grupo de contadores](../application.md#counter-lifetime) permite compartir los datos del tokenizador entre modelos.

Al editar un texto largo, pasa cada versión completa a [`counter.recount(text)`](../application.md#edited-documents). El contador reutiliza los recuentos de los fragmentos sin cambios cuando el tokenizador puede separarlos de forma segura. [Versiones y métodos por lenguaje](../bindings.md)

[Migración desde Lexcount](../migration.md)

## Cómo interpretar el resultado

- `exact` — El recuento de texto coincide con el del tokenizador local seleccionado.
- `formula` — Una regla propia del modelo convierte datos como las dimensiones de una imagen en tokens.
- `estimate` — El cálculo se basa en un tokenizador reconstruido, un modelo sustituto, un muestreo o una regla alternativa.

Consulta `quality` y `method` en el resultado. Activa `exact_text: true` para rechazar las estimaciones de texto sin formato. El formato del chat, las herramientas y los archivos multimedia pueden afectar al total que indique el proveedor. Si tu modelo no figura en el catálogo, [carga tu propio tokenizador](../application.md#bring-your-own-tokenizer).

## Más información

- [Ejemplos para Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly y la CLI](../examples.md)
- [Solicitudes, lotes, división de documentos y precios](../application.md)
- [Límites de los modelos de embeddings, imágenes, PDF, audio y vídeo](../multimodal.md)
- [Estudio de tokenizadores de modelos coreanos](../studies/korean-tokenizers.md)
- [Pruebas de rendimiento anteriores](../benchmarks.md) · [Verificación](../verification.md) · [Cómo contribuir](../../CONTRIBUTING.md) · [Licencia MIT](../../LICENSE)
