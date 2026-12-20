"""Generate isolated shortlist workers. Keep the public estimator untouched."""

import argparse
import json
import subprocess

import numpy as np
from accuracy import metrics
from cache_lab import GROUPS, HERE, LAB, TRAIN, csv_out, original, worker
from labels import group_counts, inputs

SPECS = (
    "p16",
    "c16",
    "k18",
    "m18",
    "m20",
    "m22",
    "t16",
    "t18",
    "p16+m18",
    "p16+m20",
    "p16+h16",
    "p16+h18",
    "p16+h20",
    "k18+h18",
    "t18+h18",
)
EXE = LAB / "sieve/target/release/climb"


def scalar(spec, j):
    fields, loads, outputs = [], [], []
    prefix = 0
    offset = 0
    for op in spec.split("+"):
        kind, b = op[0], int(op[1:])
        if kind in "mt":
            fields.append("pairs: &'a [[u8;2];65536],")
            loads.append(
                f"pairs: buf[{prefix}..{prefix + 131072}].as_chunks::<2>().0.try_into().unwrap(),"
            )
            prefix += 131072
        if kind in "kt":
            fields.append("cls: &'a [u8;256],")
            loads.append(f"cls: buf[{prefix}..{prefix + 256}].try_into().unwrap(),")
            prefix += 256
        if kind == "p":
            expr = "x & 65535"
        elif kind == "c":
            expr = "(x>>8) & 65535"
        elif kind in ("u", "v"):
            z = "x" if kind == "u" else "(x>>8)"
            expr = f"({z}&127)|(({z}>>1)&0x3f80)"
        elif kind == "g":
            expr = "(x&31)|((x>>3)&0x3e0)|((x>>6)&0x7c00)"
        elif kind == "m":
            expr = f"(self.word(x)<<{b // 2}) | self.word(x>>16)"
        elif kind == "t":
            expr = "(self.word(x>>8)<<6) | self.class(x)"
        elif kind == "k":
            expr = "(self.class(x)<<12)|(self.class(x>>8)<<6)|self.class(x>>16)"
        elif kind == "h":
            expr = f"x.wrapping_mul(0x9e3779b9) >> {32 - b}"
        elif kind == "r":
            expr = f"(x&0xffffff).wrapping_mul(0x9e3779b9) >> {32 - b}"
        elif kind in ("d", "f"):
            mask = (1 << (40 if kind == "d" else 48)) - 1
            expr = f"(w&{mask}).wrapping_mul(0x9e3779b97f4a7c15) >> {64 - b}"
        elif kind == "z":
            expr = f"((x.wrapping_mul(0x9e3779b9) >> {35 - b})<<3) | ((w as u32)&7)"
        else:
            raise ValueError(kind)
        outputs.append(f"i64::from(self.s[{offset} + ({expr}) as usize])")
        offset += 1 << b
    fields.append(f"s: &'a [u8;{offset}],")
    loads.append(f"s: buf[{prefix}..].try_into().unwrap(),")
    score = " + ".join(outputs) + f" - {128 * (len(outputs) - 1)}"
    helpers = ""
    if any(t.startswith(("m", "t")) for t in spec.split("+")):
        helpers += "#[inline(always)] fn word(&self,x:u32)->u32{u32::from(u16::from_le_bytes(self.pairs[(x&65535) as usize]))}\n"
    if any(t.startswith(("t", "k")) for t in spec.split("+")):
        helpers += "#[inline(always)] fn class(&self,x:u32)->u32{u32::from(self.cls[(x&255) as usize])}\n"
    return f"""
    struct S{j}<'a>{{{"".join(fields)}}}
    impl<'a> S{j}<'a> {{
        fn new(buf:&'a [u8])->Self {{Self{{{"".join(loads)}}}}}
        {helpers}
    }}
    impl Lookup for S{j}<'_>{{
        #[inline(always)] fn get(&self,w:u64)->i64{{let x=(w>>8)as u32; {score}}}
    }}
    """


def make(specs):
    variants = sorted({op.split(":")[-1] for op in specs})
    src = original("src/v3/segmented.rs").decode()
    helpers = src[
        src.index("#[inline(always)]\nfn load") : src.index("impl<'a> Segmented<'a> {")
    ]
    body = src[
        src.index("    #[inline(always)]\n    fn section") : src.index(
            "    /// Estimate a count"
        )
    ]
    before = body.index("            let entry")
    after = body.index("        // Average")
    body = (
        body[:before]
        + """
            let slot = (h >> self.shift) as usize;
            if LANES == 1 {
                let entry = u16::from_le_bytes(self.words[slot]);
                if entry > 4095 && (entry ^ (h >> 20) as u16) & 4095 == 0 {
                    return i64::from(entry >> 12) * 128;
                }
            } else if LANES==3 {
                let v=u64::from_le_bytes(self.words.as_chunks::<4>().0[slot].as_flattened().try_into().unwrap());
                let tag=(h>>20)&0x1ffff;
                const LANES3:u64=1|(1<<21)|(1<<42);
                let delta=(v^(tag*LANES3))&(LANES3*0x1ffff);
                let matches=!(delta+LANES3*0x1ffff)&(LANES3<<17);
                if matches!=0 {
                    let count=(v>>matches.trailing_zeros())&15;
                    if count!=0 {return count as i64*128;}
                }
            } else {
                let tag = (h >> 20) & 4095;
                let v = if LANES==2 {
                    u64::from(u32::from_le_bytes(self.words.as_chunks::<2>().0[slot].as_flattened().try_into().unwrap()))
                } else {
                    u64::from_le_bytes(self.words.as_chunks::<4>().0[slot].as_flattened().try_into().unwrap())
                };
                let delta = (v ^ (tag * 0x0001_0001_0001_0001)) & 0x0fff_0fff_0fff_0fff;
                let m = !(delta + 0x0fff_0fff_0fff_0fff) & 0x1000_1000_1000_1000;
                if m != 0 {
                    let count=(v>>m.trailing_zeros())&15;
                    if count != 0 {return count as i64 * 128;}
                }
            }
        }
    """
        + body[after:]
    )
    body = body.replace("if n <= SHORT {", "if n <= self.cutoff {")
    body = body.replace("if len <= 16 {", "if len <= 16 && !self.words.is_empty() {")
    body = body.replace(
        "if n <= self.cutoff {",
        """if n <= 6 && self.cutoff == 0 {
                let mut pad = [255; 16];
                pad[2..n+2].copy_from_slice(b);
                return finish64(self.section::<2>(&pad[..n+7]),n);
            }
            if n <= self.cutoff {""",
    )
    body = body.replace("n <= 6 &&", "n <= 7 &&")
    models = "\n".join(scalar(key, j) for j, key in enumerate(variants))
    arms = "\n".join(
        f'"{key}" => handle::<_,{key.partition(":")[0] if ":" in key else 1}>(S{variants.index(key.split(":")[-1])}::new(buf),profile,words,cutoff,texts,timed),'
        for key in specs
    )
    return (
        """
    extern crate std;
    use super::{budget, offset, finish64, Profile, run_for_profile, run_candidate, unicode_run};
    use std::{string::String, vec::Vec, hint::black_box, time::Instant};
    trait Lookup { fn get(&self, w:u64)->i64; }
    const SHORT:usize=512;
    const BLOCK:usize=32;
    struct Probe<'a, S,const LANES:usize>{
        profile: Profile,
        words:&'a [[u8;2]],
        shift:u32,
        key:S,
        cutoff:usize,
    }
    """
        + helpers
        + models
        + """
    impl<S:Lookup,const LANES:usize> Probe<'_, S,LANES> {
        #[inline(always)] fn point(&self,w:u64)->i64 {self.key.get(w)}
    """
        + body
        + """
    }
    fn handle<S:Lookup,const LANES:usize>(key:S,profile:Profile,words:&[u8],cutoff:usize,texts:&[String],timed:bool)->Vec<u64>{
        let words=words.as_chunks::<2>().0;
        assert!(words.is_empty()||words.len().is_power_of_two());
        assert!([0,32,64,128,256,512].contains(&cutoff));
        let width=if LANES==3 {4} else {LANES};
        let counter=Probe::<_, LANES>{key,profile,words,cutoff,shift:64-(words.len()/width).trailing_zeros()};
        if timed {
            (0..3).map(|_|{
                let t=Instant::now();
                for text in texts {black_box(counter.tokens(black_box(text)));}
                t.elapsed().as_nanos() as u64
            }).collect()
        } else {
            texts.iter().map(|s| counter.tokens(s)).collect()
        }
    }
    pub fn run(name:&str,buf:&[u8],id:u8,words:&[u8],cutoff:usize,texts:&[String],timed:bool)->Vec<u64>{
        let profile=Profile::from_index(id).unwrap();
        match name {
    """
        + arms
        + """
        _=>panic!("unknown spec"),
        }
    }
    """
    )


def build(specs):
    body = make(specs)

    def transform(path, src):
        if path == "src/v3/mod.rs":
            return src + "\n#[allow(missing_docs)] pub mod probe {" + body + "\n}\n"
        return src

    worker("sieve", (HERE / "sieve.rs").read_text(), transform)


def panel(groups):
    paths = [p for tag, group in groups for p in inputs(group)]
    texts = [s for p in paths for s in json.loads(p.read_bytes())]
    return paths, texts


def call(paths, jobs):
    result = subprocess.run(
        [EXE, *paths],
        check=True,
        input=json.dumps(jobs).encode(),
        stdout=subprocess.PIPE,
    )
    outputs = [
        np.asarray(json.loads(line), dtype=np.int64)
        for line in result.stdout.splitlines()
    ]
    assert len(outputs) == len(jobs)
    return outputs


def job(folder, spec, i, bits, cutoff, timed=False):
    name = spec.split(":")[-1]
    book = TRAIN / f"words-{i}-{bits}.bin"
    if ":" in spec:
        book = LAB / "books" / f"{i}-{bits}-{spec.partition(':')[0]}.bin"
    if spec.startswith("3:"):
        assert bits == 19
        book = LAB / "tags" / f"dict-{i}-3.bin"
    return (
        spec,
        str(LAB / "scores" / folder / f"{name}-{i}.bin"),
        i,
        str(book) if bits else "",
        cutoff,
        timed,
    )


def assess(folder, specs, ids, bits, cutoffs, groups):
    paths, texts = panel(groups)
    rows = []
    for i in ids:
        truth = [group_counts(tag, i, g)["y"] for tag, g in groups]
        edges = np.cumsum([0, *map(len, truth)])
        assert edges[-1] == len(texts)
        for spec in specs:
            config = [(k, c) for k in bits for c in cutoffs if k or c <= 128]
            jobs = [job(folder, spec, i, k, c) for k, c in config]
            data = call(paths, jobs)
            for (k, c), z in zip(config, data, strict=True):
                assert z.shape == (len(texts),)
                vals = []
                for j, (_, g) in enumerate(groups):
                    a = metrics(truth[j], z[edges[j] : edges[j + 1]])
                    rows.append(
                        {
                            "profile": i,
                            "spec": spec,
                            "bits": k,
                            "cutoff": c,
                            "group": g,
                            **a,
                        }
                    )
                    vals.append(round(a["wape"], 2))
                print(i, spec, k, c, vals, flush=True)
    csv_out("screen.csv", rows, LAB / "scores" / folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "assess"))
    ap.add_argument("folder")
    ap.add_argument("specs", nargs="*", default=SPECS)
    ap.add_argument("--ids", type=int, nargs="+", default=[0])
    ap.add_argument("--bits", type=int, nargs="+", default=[0, 12, 14, 16, 18])
    ap.add_argument("--cutoffs", type=int, nargs="+", default=[128])
    args = ap.parse_args()
    if args.op == "build":
        build(args.specs)
    else:
        assess(
            args.folder,
            args.specs,
            args.ids,
            args.bits,
            args.cutoffs,
            [("short", g) for g in GROUPS]
            + [("repeat", "repeat_documents"), ("repeat", "repeat_rust")],
        )
