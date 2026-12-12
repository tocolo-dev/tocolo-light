import json
import sys

from lexcount import Counter


def observe(call):
    try:
        return call(), None
    except ValueError as exc:
        return None, str(exc)


def public_method(counter, payload):
    args = dict(payload)
    op = args.pop("op")
    if op in ("plan_batch", "plan_batch_with_costs"):
        args.update(args.pop("planner"))
    if "options" in args:
        args.update(args.pop("options"))
    value = getattr(counter, op)(**args)
    if op == "token_spans":
        return [list(pair) for pair in value]
    if op == "text" and counter.text_batch(["", args["text"]]) != [0, value["tokens"]]:
        raise AssertionError("batch and scalar counts disagree")
    return value


with Counter(sys.argv[1], cache=sys.argv[2]) as counter:
    payload = json.loads(sys.argv[3])
    generic = observe(lambda: counter.count(payload))
    typed = observe(lambda: public_method(counter, payload))
    if typed != generic or type(typed[0]) is not type(generic[0]):
        raise AssertionError((typed, generic))
    value, error = typed
    if error is not None:
        print(error, file=sys.stderr)
        sys.exit(42)
    print(json.dumps(value))
