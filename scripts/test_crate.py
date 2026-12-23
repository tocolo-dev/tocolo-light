"""Test the built crate in isolation, including the guide and generated tables."""

import subprocess
import tarfile
import tempfile
from pathlib import Path

from check_links import check_packaged_links
from package import ROOT, TARGET, VERSION, require_checks


def main():
    require_checks()
    package = f"tocolo-light-{VERSION}"
    archive = TARGET / "package" / f"{package}.crate"
    required = [
        "LICENSE",
        "NOTICE",
        "README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "build.rs",
        "bindings/js/README.md",
        "bindings/python/README.md",
        "lab/README.md",
        "docs/v3.md",
        "tests/accuracy.tsv",
        "tests/chat.tsv",
        "tests/contract.tsv",
        "tests/contract-v3.tsv",
    ]
    assert archive.stat().st_size < 5 * 1024 * 1024, (
        f"{archive.name} ({archive.stat().st_size} B) exceeds 5 MiB target budget"
    )
    # Cargo treats crates in target/package as standalone packages.
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp:
        work = Path(temp)
        with tarfile.open(archive) as crate:
            for item in crate:
                path = Path(item.name)
                if (
                    not item.isfile()
                    or path.parts[0] != package
                    or any(x in path.parts for x in ("..", "target", "dist", ".git"))
                    or (len(path.parts) > 2 and path.parts[1] == "lab" and path.parts[2:] != ("README.md",))
                ):
                    raise ValueError(f"Unexpected archive entry {item.name}")
                file = work / path
                file.parent.mkdir(parents=True, exist_ok=True)
                with file.open("xb") as stream:
                    stream.write(crate.extractfile(item).read())

        directory = work / package
        check_packaged_links(
            [p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()],
            lambda name: (directory / name).read_bytes(),
        )
        for pattern in ("README.*.md", "src/**/*", "docs/*.md", "tests/*.rs", "tests/*.tsv", "examples/**/*"):
            for path in ROOT.glob(pattern):
                if path.is_file():
                    required.append(path.relative_to(ROOT).as_posix())
        for relative in sorted(set(required)):
            if (work / package / relative).read_bytes() != (
                ROOT / relative
            ).read_bytes():
                raise ValueError(f"Stale crate entry {relative}")
        if (work / package / "Cargo.toml.orig").read_bytes() != (ROOT / "Cargo.toml").read_bytes():
            raise ValueError("Stale Cargo.toml in crate")

        subprocess.run(
            ["cargo", "test", "--locked", "--offline", "--release"],
            cwd=work / package,
            check=True,
        )

        client = work / "consumer"
        (client / "src").mkdir(parents=True)
        (client / "Cargo.toml").write_text(f"""[workspace]
[package]
name = "light-consumer"
version = "0.0.0"
edition = "2024"
publish = false
[features]
default = ["full"]
full = ["tocolo-light/v3"]
universal = ["tocolo-light/universal-only"]
[dependencies]
tocolo-light = {{ path = "../{package}", default-features = false }}
""")
        # A library using only v1 can share a graph with callers enabling
        # either v3 feature. It must keep its explicit v1 result type.
        (client / "src/lib.rs").write_text("""#![no_std]
#![forbid(unsafe_code)]
use tocolo_light::v1;

pub fn legacy(text: &str) -> v1::Estimate {
    v1::Estimator::new("gpt-4o").unwrap().estimate(text)
}
""")
        (client / "src/main.rs").write_text(
            """fn main() {
    let old = light_consumer::legacy("hello world");
    assert_eq!(old.method, "tocolo-light-v1");
    assert_eq!(old.tokens, 2);
    #[cfg(feature = "full")]
    check_full();
    #[cfg(all(feature = "universal", not(feature = "full")))]
    check_universal();
}

#[cfg(all(feature = "universal", not(feature = "full")))]
fn check_universal() {
    use tocolo_light::{Estimator, Family, Fragment, Profile, Stream};
    assert!(Estimator::new("claude-modern").is_err());
    let est = Estimator::from_family(Family::resolve("glm5").unwrap());
    assert_eq!(est.profile(), Profile::Universal);
    let text = "0123456789";
    let mut stream = est.stream();
    let count = stream.push(text).unwrap();
    let saved = est.prepare(text).to_raw();
    assert_eq!(Fragment::from_raw(saved).unwrap().tokens(), count);
    assert_eq!(Stream::from_raw(stream.to_raw()).unwrap().tokens(), count);
}

#[cfg(feature = "full")]
fn check_full() {
    use tocolo_light::{Estimate, Estimator, Mode, estimate, tokens, v3};

    let quick = tokens("hello world");
    assert!(quick >= 2);
    let u: Estimate = estimate("hello world");
    assert_eq!(u.method, "tocolo-light-v3");
    assert_eq!(u.mode, Mode::Selective);
    assert_eq!(u.family.name(), "universal");

    let c3 = Estimator::new("claude-modern").unwrap();
    let r3: Estimate = c3.estimate("hello world");
    assert_eq!(r3.method, "tocolo-light-v3");
    assert_eq!(r3.mode, Mode::Selective);
    assert_eq!(r3, v3::Estimator::new("claude-modern").unwrap().estimate("hello world"));

    let mut s = c3.stream();
    let ptok = s.push("hello ").unwrap();
    s.push("world").unwrap();
    assert_eq!(s.tokens(), c3.with_mode(Mode::Full).tokens("hello world"));
    let mut rs = c3.resume("hello ", ptok).unwrap();
    assert!(rs.push("world").unwrap().abs_diff(s.tokens()) <= 1);
    let f = c3.prepare("hello ").join(c3.prepare("world")).unwrap();
    assert_eq!(f.tokens(), s.tokens());
    assert!(f.averaged_tokens().abs_diff(s.tokens()) <= 2);
}
"""
        )
        subprocess.run(
            ["cargo", "run", "--release", "--offline"], cwd=client, check=True
        )
        fences = "`" * 3
        readme = (work / package / "README.md").read_text(encoding="utf-8")
        example = readme.split(f"{fences}rust\n", 1)[1].split(f"\n{fences}", 1)[0]
        (client / "examples").mkdir()
        (client / "examples/readme.rs").write_text(example, encoding="utf-8")
        subprocess.run(
            ["cargo", "run", "--release", "--locked", "--offline", "--example", "readme"],
            cwd=client, check=True,
        )
        for flags in ([], ["--features", "universal"], ["--all-features"]):
            subprocess.run(
                ["cargo", "run", "--locked", "--offline", "--no-default-features", *flags],
                cwd=client, check=True,
            )
        print("Packaged Rust crate and external consumer passed in all four feature combinations")


if __name__ == "__main__":
    main()
