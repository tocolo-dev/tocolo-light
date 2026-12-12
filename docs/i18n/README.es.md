# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · **Español** · [Français](README.fr.md) · [한국어](README.ko.md)

Lexcount cuenta tokens en tu equipo. Antes de enviar una solicitud puedes comprobar si cabe en la ventana de contexto, dividir documentos para generar embeddings o estimar el coste. La biblioteca de Rust, la CLI y las interfaces para otros lenguajes comparten el mismo motor. El recuento no requiere claves de API ni pesos del modelo.

El [catálogo](../../docs/models.md) incluye **504 identificadores de modelo**, con sus alias. Para texto sin formato, 39 permiten un recuento exacto con las codificaciones incluidas y otros 238 al instalar el tokenizador correspondiente. Los 227 restantes ofrecen estimaciones. [Cómo medimos la cobertura](../../docs/coverage.md)

## Prueba desde la raíz del repositorio · resultado esperado `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

Si el directorio lexcount está junto al de tu proyecto, añade esta dependencia. Reutiliza el contador entre llamadas. Los límites de los intervalos de bytes pueden caer dentro de un carácter UTF-8.

```toml
[dependencies]
lexcount = { path = "../lexcount" }
```

```rust
use lexcount::{Counter, Options};

fn main() -> Result<(), lexcount::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[Compila e instala el paquete wheel](../../docs/examples.md#python--nodejs--typescript) y compara el recuento de texto sin formato con el de una solicitud estructurada.

```python
from lexcount import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**En tu aplicación, abre un contador por modelo.** Reutilízalo entre solicitudes y ciérralo al apagar la aplicación. Un [grupo de contadores](../application.md#counter-lifetime) permite compartir los datos del tokenizador entre modelos.

Al editar un texto largo, pasa cada versión completa a [`counter.recount(text)`](../application.md#edited-documents). Si el tokenizador puede separar las partes de forma segura, reutiliza los recuentos de los fragmentos sin cambios. [Versiones y métodos por lenguaje](../bindings.md)

## Cómo interpretar el resultado

- `exact` — El recuento de texto coincide con el del tokenizador local seleccionado.
- `formula` — Una regla propia del modelo convierte datos como las dimensiones de una imagen en tokens.
- `estimate` — El recuento procede de una reconstrucción, una aproximación con otro modelo, un muestreo o una regla de respaldo.

Consulta `quality` y `method` en el resultado. Activa `exact_text: true` para rechazar las estimaciones de texto sin formato. El formato del chat, las herramientas y los archivos multimedia pueden cambiar el total del proveedor. Para un modelo fuera del catálogo, [carga tu propio tokenizador](../../docs/application.md#bring-your-own-tokenizer).

## Más información

- [Ejemplos para Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly y la CLI](../../docs/examples.md)
- [Solicitudes, lotes, división de documentos y precios](../../docs/application.md)
- [Límites de los modelos de embeddings, imágenes, PDF, audio y vídeo](../../docs/multimodal.md)
- [Estudio de tokenizadores de modelos coreanos](../../docs/studies/korean-tokenizers.md)
- [Pruebas de rendimiento anteriores](../../docs/benchmarks.md) · [Verificación](../../docs/verification.md) · [Cómo contribuir](../../CONTRIBUTING.md) · [Licencia MIT](../../LICENSE)
