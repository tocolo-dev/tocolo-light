"""Test the built crate in isolation, including the guide and generated tables."""

import subprocess
import tarfile
import tempfile
from pathlib import Path

from package import ROOT, TARGET, VERSION, require_checks


def main():
    require_checks()
    package = f"tocolo-light-{VERSION}"
    archive = TARGET / "package" / f"{package}.crate"
    required = [
        "LICENSE",
        "NOTICE",
        "README.md",
        "bindings/js/README.md",
        "bindings/python/README.md",
        "lab/README.md",
        "docs/v3.md",
        "tests/accuracy.tsv",
        "tests/chat.tsv",
        "tests/contract.tsv",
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

        for path in (ROOT / "src").rglob("*"):
            if path.is_file():
                required.append(path.relative_to(ROOT).as_posix())
        for relative in required:
            if (work / package / relative).read_bytes() != (
                ROOT / relative
            ).read_bytes():
                raise ValueError(f"Stale crate entry {relative}")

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
[dependencies]
tocolo-light = {{ path = "../{package}" }}
""")
        (client / "src/main.rs").write_text(
            """use tocolo_light::{Estimate, Estimator, Mode, estimate, tokens, v1, v3};

fn main() {
    let old: v1::Estimate = v1::Estimator::new("gpt-4o").unwrap().estimate("hello world");
    assert_eq!(old.method, "tocolo-light-v1");
    assert_eq!(old.tokens, 2);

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
        print("Packaged Rust crate and external consumer passed")


if __name__ == "__main__":
    main()
