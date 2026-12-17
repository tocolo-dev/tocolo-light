"""Install the decimal guard only in an isolated Rust research assembly."""

from energy import put
from profiles import ROOT


def install(light):
    # Lab workers and the two frozen previews must stay reproducible.
    # This overlay changes the candidate check inside the new assembly
    # only. Leave all scoring, sampling and model resolution code intact.
    target = light / "src/v2"
    if not (target / "boundary/stream/splice.rs").is_file():
        raise ValueError("Assemble the composer before adding the decimal rule")
    changes = {
        name: [("Run::candidate(b)", "super::numbers::candidate(b, family)")]
        for name in ("boundary.rs", "fold.rs", "six.rs")
    }
    for name in ("fold.rs", "six.rs"):
        changes[name].append(("Mode, Run, offset", "Mode, offset"))
    changes["boundary/stream.rs"] = [
        (
            "Run::candidate(b)",
            "super::super::numbers::candidate(b, self.base.family())",
        ),
        ("fn initial(s: &str)", "fn initial(s: &str, family: Family)"),
        (
            "if first.is_ascii_digit() {",
            "if first.is_ascii_digit() && !super::super::numbers::variable(family) {",
        ),
        ("Pattern::initial(text)", "Pattern::initial(text, self.model.base.family())"),
    ]
    changes["boundary/stream/splice.rs"] = [
        ("Pattern::initial(text)", "Pattern::initial(text, self.pair.base.family())")
    ]
    for name, edits in changes.items():
        p = target / name
        data = p.read_text()
        for old, new in edits:
            if data.count(old) != 1:
                raise ValueError(f"Unexpected input in {name}")
            data = data.replace(old, new)
        put(p, data.encode())
    mod = target / "mod.rs"
    put(mod, mod.read_bytes() + b"\nmod numbers;\n")
    put(target / "numbers.rs", (ROOT / "lab/numbers.rs").read_bytes())
