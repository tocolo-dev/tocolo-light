"""Stage the warning and optional exact checks in a dedicated Rust process."""

import confirm_build
import linked
from build import put
from cache_lab import LAB
from traces import HERE

CRATE = LAB / "warning-agent"
EXE = CRATE / "target/release/cascade"


def source():
    marker = '                "pair" => run.recount(|s| c.tokens(s)),'
    actions = """
                "signal" => run.serve(|| (), |_, _, chunk, known|{
                    u64::from(known.is_none() && warning::repetitive(chunk))
                }),
                "warn" => warning::replay(&run,c,name,None),
                "replace" | "restart" | "length" | "auto_restart" => {
                    let exact = Counter::new(model, Options {
                        cache: Some(&assets),
                        exact_text: true,
                    }).unwrap();
                    assert_eq!(exact.text_quality().to_string(), "exact");
                    warning::replay(&run,c,name,Some(&exact));
                }
    """
    main = confirm_build.change(linked.source(), marker, actions + marker)
    return main + "\nmod warning;\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    put(CRATE / "src/warning.rs", (HERE / "warning.rs").read_bytes())
    linked.build(CRATE, source)
