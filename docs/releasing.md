# Verification and distribution

Version 0.1.0 is an unpublished prototype. The repository has its own history,
versioning, API, naming and distribution files. No publishing credentials or
remote repository are required for local verification. The local verification commands do not upload
artifacts. The separate GitHub workflows below can upload files. Package names and identifiers are provisional.

## Check the core

Use a clean checkout and the toolchains for the targets being exercised.
The Rust workspace has no third-party dependencies.

```sh
export CARGO_NET_OFFLINE=true
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo clippy --no-default-features --all-targets --locked --offline -- -D warnings
cargo clippy --lib --no-default-features --features universal-only --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test --no-default-features --locked --offline
cargo test --lib --no-default-features --features universal-only --locked --offline
cargo test --examples --locked --offline
cargo test --workspace --locked --offline --release
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked --offline -p tocolo-light
cargo check --target wasm32-unknown-unknown --lib --locked --offline
python3 scripts/headers.py --check
python3 scripts/check_links.py
python3 scripts/sync_check.py --strict   # when upstream tocolo checkout is present
cargo package --locked --offline -p tocolo-light
python3 scripts/test_crate.py
```

The crate check compares runtime files, reference cases, credits, and
documentation with the checkout, enforces the `< 5 MiB` compressed `.crate`
budget (currently ~3.6 MiB), runs the packaged Rust tests, and builds a
separate consumer exercising the unified default API (`tokens`, `estimate`,
`Estimator`, `Stream::resume`, `Fragment::averaged_tokens`) and legacy `v1`
API. The private runner lives in `lab/runner` so that Cargo can include
`lab/README.md`.

Repeat the tests with the minimum supported Rust version. Also verify the
CLI with stdin and a file, and a fresh checkout without `target/` or `dist/`.
The pinned source export for the lab is optional. Follow
[the lab guide](../lab/README.md) to redo the calibration, reference checks,
accuracy and timing reports.

## Test installed artifacts

On a Unix build host with Python 3.11+, npm, Rust with the Wasm target,
and a C++17 compiler, run

```sh
python3 scripts/package.py --abi3
TYPESCRIPT_TGZ="$PWD/target/typescript-5.9.3.tgz" python3 scripts/test_packages.py
python3 scripts/test_bindings.py c go ruby swift
python3 scripts/test_bindings.py jvm dotnet browser
python3 scripts/package_extra.py
```

The `--abi3` option compiles [accelerator.c](../bindings/python/accelerator.c)
against CPython 3.10+ headers on macOS, Linux (`manylinux_2_28`), and Windows
MSVC. Omit it for just the portable Python binding. The native ZIP also bundles
relocatable `lib/pkgconfig/tocolo-light.pc` and
`lib/cmake/TocoloLight/TocoloLightConfig.cmake`, and a Homebrew formula template
lives in [packaging/homebrew/tocolo-light.rb](../packaging/homebrew/tocolo-light.rb).
Test both wheels on the supported versions and confirm a clean install selects
the right build. This host ran the same contract on CPython 3.10 through 3.14
and tested the portable wheel with free-threaded 3.14.

The package tests use temporary directories, an isolated Python environment
and offline npm installation. They unpack the native kit, run its CLI and
link against the extracted headers and library. Omit `TYPESCRIPT_TGZ` only
to skip the TypeScript compilation check. Per-language test lanes can run
individually. `package_extra.py --only` accepts `ruby`, `jvm` or `dotnet`.
It builds a host-specific gem, JAR or NuGet package and exercises it in a
separate consumer before copying it to `dist/`.

| Lane | Tools and local settings |
| --- | --- |
| C and C++ | C11, C++17, host linker |
| Go | Go 1.20+, cgo and a C compiler |
| Swift | SwiftPM 5.9+, local system library |
| Ruby | Ruby with Fiddle and RubyGems |
| Java and Kotlin | JDK 17+, `JNA_JAR` pointing to JNA JPMS 5.19.1, `KOTLIN_HOME` pointing to a Kotlin compiler |
| .NET | .NET 10 SDK on PATH, or `DOTNET` pointing to the executable |
| Browser | Node, `PLAYWRIGHT_CORE` pointing to Playwright Core `index.mjs`, `CHROMIUM` for a custom executable if needed |

The JVM defaults use `target/tools/jna-jpms-5.19.1.jar` and
`target/tools/kotlinc`. The browser default uses
`target/browser/node_modules/playwright-core/index.mjs` and its installed
Chromium. The browser test blocks external networking, verifies the packaged
module, exercises the standalone playground and captures desktop and mobile
widths under `target/check/`.

## GitHub Actions CI & Release Workflows

- [.github/workflows/ci.yml](../.github/workflows/ci.yml) runs Rust checks,
  header sync, markdown link verification, packaging, bindings, and the offline
  Playwright Chromium WASM + playground suite across Linux, macOS, and Windows.
- [.github/workflows/release.yml](../.github/workflows/release.yml) builds
  native archives, Python wheels, an npm tarball and a standalone Rust crate.
  Manual dispatch runs checks and retains build artifacts. It creates no
  release and does not deploy Pages. A pushed version tag must match Cargo.
  After CI and package tests pass, the workflow creates a draft for that tag.
  Check each archive, both notices and SHA256SUMS.txt before publishing it.
- [.github/workflows/pages.yml](../.github/workflows/pages.yml) builds and
  deploys the site for a published release or a manual Pages run. It rebuilds
  the playground from that ref. Review the selected ref first.
- Registry uploads are separate. The workflow creates no registry entries.

## Release review

- Test reference accuracy and binding parity independently. The 80-text
  [regression](../tests/accuracy.tsv) uses exact local reference labels.
  The 66 [binding cases](../tests/contract.tsv) freeze Light's own results.
  Contract agreement alone cannot establish accuracy.
- Keep the C ABI at v1 for compatible changes. Preserve family indices, mode
  values, exported symbols and output layout. Document a new method version
  if the algorithm changes incompatibly. Keep earlier outputs available for
  comparison when weights change.
- Check version numbers across Cargo, npm, Python, Ruby, Maven and NuGet.
  Inspect each archive, include license and attribution, review third-party
  terms and verify checksums. Keep calibration data, toolchains, third-party
  caches and the original repository out of distribution archives.
- The current native packages target the build host. The first run tested
  macOS arm64, Node 22 and Chromium 145. The Linux and Windows Rust checks
  were compile checks only. Run real installation tests on each target OS
  before advertising support. For multi-platform release, verify compatible
  wheel tags, native loaders, architecture names and signing requirements.
  Combine the NuGet runtime folders in one versioned package.
- On Windows, the native ZIP must provide both the DLL and its import library.
  The archive test invokes MSVC and runs a consumer using the extracted DLL.
- Confirm repository URLs, package ownership and registry availability before
  a public release. Go needs a public module path. Swift distribution will
  need a separately supplied library or a packaged binary target. A Maven
  publication needs a verified namespace and native classifier strategy.
  Keep every public name, tag and publishing workflow independent of Tocolo.
