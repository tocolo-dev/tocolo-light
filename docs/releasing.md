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
python3 scripts/release_assets.py
python3 scripts/test_release.py
python3 scripts/sync_check.py --strict   # requires reference model metadata
python3 lab/catalog.py --check           # requires the pinned export under target/reference
cargo package --locked --offline -p tocolo-light
python3 scripts/test_crate.py
```

The crate check compares runtime files, reference cases, credits, and
documentation with the checkout, enforces the `< 5 MiB` compressed `.crate`
budget (currently ~3.6 MiB), runs the packaged Rust tests, and builds a
separate consumer exercising the default API, the legacy-only and
Universal-only builds, and the combination of both features. A `no_std`
client also checks the explicit `v1::Estimate` type in each graph.
The private runner lives in `lab/runner` so that Cargo can include
`lab/README.md`. The crate and native ZIP include the offline user guides
and the lab's credits. Source links for scripts and archived reports point
to the planned release tag. After a version bump, run
`python3 scripts/check_links.py --update-tag` and review the diff. The link
checks validate source paths locally. Confirm the public repository and tag
destinations separately before announcing the release.

Repeat the tests with the minimum supported Rust version. Also verify the
CLI with stdin and a file, and a fresh checkout without `target/` or `dist/`.
The pinned source export for the lab is optional. The last two catalog
checks above require reference data. The sync check reads the directory
specified by `--tocolo PATH`, then `TOCOLO_REPO` if no path was given,
and otherwise `target/reference`. A missing explicit reference is an error.
It checks the local profile order, alias table and representative routes.
Strict mode also requires the representative IDs to exist upstream. It
does not compare media formulas or tokenizer counts. The generator's
`--check` compares the routing table and model guide against the pinned
export without rewriting them. Follow
[the lab guide](../lab/README.md) to redo the calibration, reference checks,
accuracy and timing reports.

## Test installed artifacts

For one complete local run on Unix, configure the tools below and run
`python3 scripts/verify_local.py --require-all`. This checks the local
packages including TypeScript, Go vet and race tests, and .NET. Without
`--require-all`, the script lists missing TypeScript and .NET checks
at the end. Upstream catalog verification still requires the optional
metadata described above. Use the hosted rehearsal for other platforms.

On a Unix build host with Python 3.11+, npm, Rust with the Wasm target,
and a C++17 compiler, run

```sh
python3 scripts/package.py --abi3
TYPESCRIPT_TGZ="$PWD/target/typescript-5.9.3.tgz" python3 scripts/test_packages.py --require-abi3
python3 scripts/test_bindings.py --go-race c go ruby swift
python3 scripts/test_bindings.py jvm dotnet browser
python3 scripts/package_extra.py
```

The `--abi3` option compiles [accelerator.c](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/bindings/python/accelerator.c)
against CPython 3.10+ headers on macOS, Linux (`manylinux_2_28`), and Windows
MSVC. Omit it for just the portable Python binding. The native ZIP also bundles
relocatable `lib/pkgconfig/tocolo-light.pc` and
`lib/cmake/TocoloLight/TocoloLightConfig.cmake`, and a Homebrew formula template
lives in [packaging/homebrew/tocolo-light.rb](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/packaging/homebrew/tocolo-light.rb).
Test both wheels on the supported versions and confirm a clean install selects
the right build. Add `--also-python /path/to/python` to the package test for
each additional interpreter. Both Linux release builders check the CPython
3.10 minimum, standard CPython 3.12 and free-threaded CPython 3.14. The
portable wheel should win on free-threaded Python. The accelerator should
win on a regular CPython install when both wheels are available.

The package tests use temporary directories, an isolated Python environment
and offline npm installation. They unpack the native kit, run its CLI and
build and run C11 and C++17 programs against the extracted headers and
library. Omit `TYPESCRIPT_TGZ` only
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

## GitHub Actions and release rehearsals

- [CI](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/.github/workflows/ci.yml) checks Rust 1.91 and the release compiler,
  generated headers, markdown links, packaging and language bindings. The
  offline Chromium job tests both npm modules, the playground and the site.
- [Release](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/.github/workflows/release.yml) runs CI, checks package versions
  and assembles an inventory from five build jobs. **Use manual dispatch on
  the exact candidate commit to rehearse.** It retains the `checked-release`
  artifact and creates no release, tag, registry entry or Pages deployment.
- Inspect the four native archives, eight wheels, crate, npm tarball, two
  Wasm modules, HTML file, license and notice. Confirm the 19 SHA-256 entries
  against the files in `checked-release` and retain the digest of the manifest.
  The packaging tests verify the installed README examples, wheel records,
  native library and header bytes, JavaScript engine and types, Python
  source and equality of loose and embedded Wasm payloads.
- A pushed version tag must match the package versions. Only the final
  tag job has write access. It verifies the manifest and files again before
  creating a draft. Review the draft and its checksums separately. Registry
  uploads remain manual.
- [Pages](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/.github/workflows/pages.yml) uses the published HTML after
  checking its digest. **Manual Pages dispatch deploys** a fresh build of
  the selected ref. Keep this separate from a release rehearsal.

Review action revisions, image digests and the hashes in
[`ci_tools.py`](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/scripts/ci_tools.py) when upgrading tools. Each Linux
builder uses a pinned glibc 2.28 image and verifies each Rust component.
The native ZIP and both wheels on each architecture share one tested
library. The explicit `--platform-tag` option accepts the host or a matching
manylinux builder. For a manylinux target the package tests require
`auditwheel show` to confirm the architecture and a glibc baseline of
2.28 or earlier. A tag alone cannot establish binary compatibility.

Each producer records the triggering commit, version, job name and SHA-256
of its tested outputs in `producer.json` before upload. Assembly verifies
these records before copying the 19 release files. The records detect
accidental changes and mixed revisions. They travel with the files and
provide no independent proof of origin. Keep the builders trusted.

To repeat the inventory check locally, check out the candidate commit
and unset any unrelated `GITHUB_SHA`. Unpack each original `dist-*`
artifact including its record into a directory with its producer name
under `incoming/`, then run
`python3 scripts/release_assets.py --assemble incoming checked`. The output
directory must be new. Check SHA-256 in it with `sha256sum --check SHA256SUMS.txt`
or `shasum -a 256 --check SHA256SUMS.txt` on macOS.

## Release review

- Test reference accuracy and binding parity independently. The 80-text
  [regression](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/tests/accuracy.tsv) uses exact local reference labels.
  The 66 [legacy cases](../tests/contract.tsv) and 100 [current cases](../tests/contract-v3.tsv)
  freeze Light's own results. Contract agreement alone cannot establish accuracy.
  Run `python3 scripts/fixtures.py` to check both contracts against the CLI.
  Use `--write` only after reviewing a deliberate change and inspect the diff.
  Each tab-separated row stores the model, mode, UTF-8 bytes in hex (`-` for
  empty), repeat count, resolved profile, estimate, bytes sampled and total
  bytes. Current rows append the Full count, range low, median and high,
  prefix budget, UTF-8 cut offset and the cost of one user message.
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
