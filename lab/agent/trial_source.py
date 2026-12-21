"""Compile a short list of fixed Rust scorers against the pinned private cores."""

import subprocess
from functools import cache

import alternate_fit
import numpy as np
import packet
import passage_fit
import recheck_truth as labels
import staging
import structure_fit
import variance_fit
import web_fit
from adapt_inputs import read
from build import digest, put
from cache_lab import LAB
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, ROOT

CRATE = LAB / "final-worker"
EXE = CRATE / "target/release/cascade"
CHECK = ROOT / "confirm_worker.json"
FITS = {
    k: f
    for f in (web_fit, structure_fit, passage_fit, variance_fit, alternate_fit)
    for k in f.KEYS
}


def choice():
    r = read(labels.CHOICE)
    assert r["selected"] == "chosen"
    assert r["confirmation"] == digest(HERE / "HEAD_TO_HEAD.md")
    return r["recipe"]


def pack(i):
    k = choice()["fit"]
    return FITS[k].pack(k, i)


def verify_tables():
    k = choice()["fit"]
    f = FITS[k]
    assert digest(f.PINS) == read(labels.CHOICE)["tables"]
    assert read(f.PINS) == f.meta()
    assert read(packet.CHECK) == packet.signature()


def pair_call(name):
    if name == "calibrated":
        return "c.tokens(s)"
    params = ",".join(str(v) for v in packet.LAYOUTS[name])
    return f"{packet.CALL}::<{params}>(&c,s)"


def branch(name, r):
    assert name.replace("_", "").isalnum()
    k = r["fit"]
    if k.startswith("one"):
        import one_eval
        import one_fit

        key = one_fit.TABLES.index(k[3:])
        size = 1 << one_fit.BITS[key]
        file = f"one/one{key}-{{i}}.bin"
        init = f"assert_eq!(&data[..8],&[79,{one_fit.BITS[key]},{key},0,i,0,0,0]);let c:&[u8;{size}]=data[8..].try_into().unwrap();"
        call = one_eval.call(key, r["layout"], table="c")
    else:
        f = FITS[k]
        file = f"{f.WORK.name}/{k}-{{i}}.tlp"
        crate = "prior" if name == "before" else "light"
        init = f"let c={crate}::v3::experimental::Pair128::from_weights(&data).unwrap();assert_eq!(c.profile().index(),i);"
        if r["layout"].startswith("every"):
            import alternate_eval

            init += "let a:&[u8;65536]=data[8..65544].try_into().unwrap();let h:&[u8;65536]=data[65544..].try_into().unwrap();"
            call = alternate_eval.call(r["layout"], fallback="c.tokens(s)")
        else:
            call = pair_call(r["layout"])
        if "below" in r:
            threshold = int(r["threshold"])
            assert threshold in (32768, 65536, 98304, 131072, 196608)
            call = f"if s.len()<{threshold} {{ {pair_call(r['below'])} }} else {{ {call} }}"
    return f"""
        "{name}" => {{
            let path=root.join(format!("agentlab/{file}"));
            let start=Instant::now();
            let data=fs::read(path).unwrap();
            {init}
            serve(args,&[("{name}",&|s| {call})],start);
        }}
    """


def source(recipes):
    head = staging.main_source().split("    let path = root.join(")[0]
    body = (
        head
        + "match method {\n"
        + "".join(branch(k, r) for k, r in recipes.items())
        + '_=>panic!("unknown trial"),\n}}\n'
    )
    one = any(r["fit"].startswith("one") for r in recipes.values())
    alt = any(r["layout"].startswith("every") for r in recipes.values())
    if one or alt:
        import one_eval
        from sampling_probe import SRC

        raw = SRC.read_text()
        phase = "const " + raw[raw.index("fn phase(") : raw.index("impl Table")]
        body += (
            phase + "\nmod packet{use super::phase;\n" + one_eval.locations() + "}\n"
        )
    for active, module in ((one, "one"), (alt, "alternate")):
        if active:
            body += (
                "mod " + module + "{\n" + (HERE / (module + ".rs")).read_text() + "}\n"
            )
    return body


def manifest():
    previous = (packet.CRATE / "Cargo.toml").read_text()
    return change(
        change(previous, 'path="core"', 'path="../packet-worker/core"'),
        'path="prior"',
        'path="../packet-worker/prior"',
    )


def build(crate, recipes):
    assert read(packet.CHECK) == packet.signature()
    put(crate / "src/main.rs", source(recipes).encode())
    put(crate / "Cargo.toml", manifest().encode())
    put(crate / "Cargo.lock", (HERE / "staging.lock").read_bytes())
    subprocess.run(["cargo", "fmt"], cwd=crate, check=True)
    for op, flags in (("clippy", ["--", "-Dwarnings"]), ("build", [])):
        subprocess.run(
            [
                "cargo",
                op,
                "--release",
                "--locked",
                "--offline",
                "--bin",
                "cascade",
                *flags,
            ],
            cwd=crate,
            check=True,
        )


def recipes():
    regular = {"fit": "web000", "layout": "calibrated"}
    return {"before": regular, "after": regular, "chosen": choice()}


def signature():
    assert (CRATE / "Cargo.toml").read_text() == manifest()
    assert digest(CRATE / "Cargo.lock") == digest(HERE / "staging.lock")
    return {
        "study": digest(labels.CHOICE),
        "builder": digest(HERE / "trial_source.py"),
        "rust": digest(CRATE / "src/main.rs"),
        "binary": digest(EXE),
        "controls": digest(packet.CHECK),
        "recipes": recipes(),
    }


def lengths(path):
    # Header lengths count UTF-8 bytes, including any JSON escapes.
    import struct

    sizes = []
    with path.open("rb") as src:
        while header := src.read(4):
            n = struct.unpack("<I", header)[0]
            assert n > 128
            sizes.append(n)
            src.seek(n, 1)
        assert src.tell() == path.stat().st_size
    return np.array(sizes)


def direct(i, path, r):
    k = r["fit"]
    if r["layout"].startswith("every"):
        import alternate_eval

        y = alternate_eval.direct(i, path, r)
        if "below" in r:
            smaller = direct(i, path, {"fit": k, "layout": r["below"]})
            y = np.where(lengths(path) < r["threshold"], smaller, y)
        return y
    if k.startswith("one"):
        import one_eval
        import one_fit

        key = one_fit.TABLES.index(k[3:])
        x = one_eval.run(i, key, [path], len(lengths(path)))
        return x[:, one_eval.METHODS.index(r["layout"])]
    weights = FITS[k].pack(k, i)
    data = subprocess.check_output([packet.SCALAR, weights, path])
    x = np.frombuffer(data, dtype="<i8").reshape(-1, len(packet.METHODS) - 1)

    def values(layout):
        return x[:, packet.METHODS.index(layout) - 1]

    y = values(r["layout"])
    if "below" in r:
        y = np.where(lengths(path) < r["threshold"], values(r["below"]), y)
    return y


@cache
def verified():
    verify_tables()
    assert read(CHECK) == signature()
    return True


def prepare():
    verify_tables()
    assert all(pack(i).stat().st_size == 131080 for i in EXACT)
    build(CRATE, recipes())
    pin(CHECK, signature())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    prepare()
    verified()
