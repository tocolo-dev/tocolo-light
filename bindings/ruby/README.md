# Lexcount Ruby Bindings

Ruby 3.3+ `Fiddle` bindings for the offline Lexcount C ABI (`lexcount_v2_*`).

## Setup

The gem declares Fiddle as a runtime dependency. When loading directly from a checkout, run `gem install fiddle` if `ruby -rfiddle -e 'puts Fiddle::VERSION'` fails. Ruby 4 requires a separate Fiddle installation.

Build the native shared library from the repository root:

```bash
cargo build --release --locked --lib --features ffi,parallel
```

Set `LEXCOUNT_LIBRARY` to the compiled `liblexcount.dylib` / `liblexcount.so` / `lexcount.dll` (or install it onto your system library search path):

```ruby
require "lexcount"

Lexcount::Counter.open("gpt-4o", exact_text: true) do |c|
  puts c.text("hello world")
  puts c.token_spans("hello world").inspect
  puts c.estimate_sampled("hello world")
end
```

See the root [README.md](../../README.md) for the complete model catalog, cache provisioning, and API documentation.
