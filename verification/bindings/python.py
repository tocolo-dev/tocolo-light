import json
import sys
from lexcount import Counter

try:
    with Counter(sys.argv[1], cache=sys.argv[2]) as counter:
        p = json.loads(sys.argv[3])
        value = counter.count(p)
        if p["op"] in ("fits", "truncate", "chunks"):
            fast = getattr(counter, p["op"])(p["text"], p["budget"])
            if fast != value or type(fast) is not type(value):
                raise AssertionError((fast, value))
        elif p["op"] == "token_spans":
            spans = [list(pair) for pair in counter.token_spans(p["text"])]
            if spans != value:
                raise AssertionError((spans, value))
        elif p["op"] in ("image", "audio", "video"):
            args = {k: v for k, v in p.items() if k != "op"}
            typed = getattr(counter, p["op"])(**args)
            if typed != value:
                raise AssertionError((typed, value))
        elif p["op"] == "text":
            if counter.text_batch(["", p["text"]]) != [0, value["tokens"]]:
                raise AssertionError("batch and scalar counts disagree")
        print(json.dumps(value))
except ValueError as exc:
    print(str(exc), file=sys.stderr)
    sys.exit(42)
