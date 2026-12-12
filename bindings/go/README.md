# Lexcount Go Bindings

Idiomatic cgo bindings to the compiled Lexcount Rust core (`liblexcount`) using the versioned C ABI (`lexcount_v2_*`).

- **Module path**: `github.com/lexcount/lexcount/bindings/go/v2`
- **Repository directory**: `bindings/go`
- **Release tag convention**: Nested Go v2 module tags use `bindings/go/v2.x.y` (for example, `bindings/go/v2.1.0`).

## Build & Link

Use a [maintained Go compiler](https://go.dev/doc/devel/release) with cgo enabled and a C compiler. The module sets the Go language level to 1.22.

Build the Rust shared library from the repository root:

```bash
cargo build --release --locked --features ffi,parallel --lib
```

Then build or test Go code with `CGO_LDFLAGS` pointing to the directory containing `liblexcount`:

```bash
# Linux / macOS
CGO_LDFLAGS="-L/path/to/lexcount/target/release -Wl,-rpath,/path/to/lexcount/target/release" \
  go test -v ./...
```

## Quickstart

```go
package main

import (
	"fmt"
	lexcount "github.com/lexcount/lexcount/bindings/go/v2"
)

func main() {
	c, err := lexcount.Open("gpt-4o", "", true)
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
