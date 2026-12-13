# Tocolo Ruby Bindings

Ruby 3.3+ `Fiddle` bindings for the offline Tocolo C ABI (`tocolo_v2_*`).

## Setup

The gem declares Fiddle as a runtime dependency. When loading directly from a checkout, run `gem install fiddle` if `ruby -rfiddle -e 'puts Fiddle::VERSION'` fails. Ruby 4 requires a separate Fiddle installation.

Build the native shared library from the repository root:

```bash
cargo build --release --locked --lib --features ffi,parallel
```

For an installed gem, set `TOCOLO_LIBRARY` to the absolute path of a trusted `libtocolo.dylib`, `libtocolo.so` or `tocolo.dll`, or pass the path as `library:`. The source checkout also recognizes its own `target/release` build. An installed gem does not search the working directory for a library.

```ruby
require "tocolo"

Tocolo::Counter.open("gpt-4o", exact_text: true) do |c|
  puts c.text("hello world")
  puts c.token_spans("hello world").inspect
  puts c.estimate_sampled("hello world")
end
```

See the root `README.md` and `docs/` in the Tocolo repository for the complete model catalog, cache provisioning, and API documentation.
