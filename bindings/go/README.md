# Tocolo Go Bindings

Idiomatic cgo bindings to the compiled Tocolo Rust core (`libtocolo`) using the versioned C ABI (`tocolo_v2_*`).

- **Module path**: `example.com/tocolo/bindings/go/v2`
- **Repository directory**: `bindings/go`
- **Release tag convention**: Nested Go v2 module tags use `bindings/go/v2.x.y` (for example, `bindings/go/v2.1.0`).

## Build & Link

Use a [maintained Go compiler](https://go.dev/doc/devel/release) with cgo enabled and a C compiler. The module sets the Go language level to 1.22.

Build the Rust shared library from the repository root:

```bash
cargo build --release --locked --features ffi,parallel --lib
```

Then build or test Go code with `CGO_LDFLAGS` pointing to the directory containing `libtocolo`:

```bash
# Linux / macOS
CGO_LDFLAGS="-L/path/to/tocolo/target/release -Wl,-rpath,/path/to/tocolo/target/release" \
  go test -v ./...
```

## Quickstart

The checkout uses a placeholder Go module path pending a public repository owner. In a consumer with its own `go.mod`, point it at your checkout before building. Adjust the relative path for your layout.

```sh
go mod edit -replace=example.com/tocolo/bindings/go/v2=../tocolo/bindings/go
go mod edit -require=example.com/tocolo/bindings/go/v2@v2.1.0
```

```go
package main

import (
	"fmt"
	tocolo "example.com/tocolo/bindings/go/v2"
)

func main() {
	c, err := tocolo.Open("gpt-4o", "", true)
	if err != nil {
		panic(err)
	}
	defer c.Close()

	n, err := c.TextTokens("hello world")
	if err != nil {
		panic(err)
	}
	fmt.Println(n) // 2
}
```

## License

MIT — see [LICENSE](LICENSE).
