"""Replay the released Dubias request/response pairs without contacting any model."""

import argparse
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
from collections import Counter as Frequencies
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings/python"))
from tocolo import Counter
from score_hosted_probes import diagnostic_texts, load_source, measured_counts

RELEASE = "https://github.com/Ikaleio/lm-detector-collections/releases/download/archive-2026-12-05"


def request_messages(request, spec):
    body = request["body"]
    endpoint = spec.get("endpoint", "https://openrouter.ai/api/v1/chat/completions")
    if request["url"] != endpoint or body["model"] != spec["wire_model"]:
        raise ValueError("Unexpected endpoint or model")
    routed = endpoint.startswith("https://openrouter.ai/")
    provider = (
        {"only": [spec["provider"]], "allow_fallbacks": False} if routed else None
    )
    if body.get("provider") != provider:
        raise ValueError("Unexpected provider selection")
    if spec.get("protocol") == "responses":
        permitted = {
            "model",
            "input",
            "instructions",
            "max_output_tokens",
            "stream",
            "store",
            "reasoning",
        }
        if routed:
            permitted.add("provider")
        effort = spec["reasoning_effort"]
        if (
            body.get("reasoning") != ({"effort": effort} if effort else None)
            or body.get("store") is not False
            or not body.get("stream")
        ):
            raise ValueError("Unexpected Responses settings")
        messages = list(body["input"])
        if "instructions" in body:
            messages.insert(0, {"role": "system", "content": body["instructions"]})
    else:
        permitted = {
            "model",
            "messages",
            "max_tokens",
            "stream",
            "provider",
            "reasoning_effort",
        }
        if body.get("reasoning_effort") != spec["reasoning_effort"]:
            raise ValueError("Unexpected reasoning effort")
        messages = body["messages"]
    if set(body) - permitted:
        raise ValueError("Unexpected request fields")
    return messages


def open_archive(directory, spec, fetch):
    path = directory / spec["file"]
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = RELEASE
        if "release" in spec:
            url = RELEASE.rsplit("/", 1)[0] + "/" + spec["release"]
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", f"{url}/{path.name}", "-o", path],
            check=True,
        )
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected archive digest for {path.name}")
    data = subprocess.check_output(["zstd", "-dc"], input=blob)
    return tarfile.open(fileobj=io.BytesIO(data))


def check_receipt(event, spec):
    """The December follow-up sets expose upstream identity on each receipt."""
    usage = event["usage"]
    if spec.get("protocol") == "responses":
        endpoints = event["openrouter_metadata"]["endpoints"]["available"]
        selected = [
            (e["provider"].lower(), e["model"]) for e in endpoints if e.get("selected")
        ]
        valid = (
            selected == [(spec["provider"], spec["selected_model"])]
            and event["status"] == "completed"
        )
        n, out = usage["input_tokens"], usage["output_tokens"]
    else:
        valid = event["provider"].lower() == spec["provider"]
        n, out = usage["prompt_tokens"], usage["completion_tokens"]
    if (
        not valid
        or event["model"] != spec["wire_model"]
        or type(n) is not int
        or n <= 0
        or type(out) is not int
        or out < 0
        or n + out != usage["total_tokens"]
        or usage["is_byok"]
    ):
        raise ValueError("Invalid provider or usage in recording")
    return n


def stream_usage(stream, responses):
    events = []
    for line in stream.decode().splitlines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            event = json.loads(line[5:])
            if responses:
                if event.get("type") not in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    continue
                event = event["response"]
            token_field = "input_tokens" if responses else "prompt_tokens"
            if (event.get("usage") or {}).get(token_field) is not None:
                events.append(event)
    return events


def holdouts(args, spec, model, hashes):
    # These archives contain raw traces only, with no enrollment manifest.
    rows = []
    pin = dict(spec["holdout"], release=spec["release"])
    responses = spec.get("protocol") == "responses"
    with open_archive(args.archives, pin, args.fetch) as archive:
        for member in archive.getmembers():
            if not member.name.endswith(".request.json"):
                continue
            prefix = member.name.removesuffix("request.json")
            req = json.load(archive.extractfile(member))
            if not responses:
                # The chat holdout sends {"reasoning":{"effort":"low"}}
                # where the enrollment sent {"reasoning_effort":"low"}.
                body = req["body"]
                if "reasoning_effort" in body or body.pop("reasoning") != {
                    "effort": spec["reasoning_effort"]
                }:
                    raise ValueError("Unexpected holdout effort")
                body["reasoning_effort"] = spec["reasoning_effort"]
            messages = request_messages(req, spec)
            (msg,) = messages
            status = json.load(archive.extractfile(prefix + "response.json"))["status"]
            raw = archive.extractfile(prefix + "body.txt").read()
            (event,) = stream_usage(raw, responses)
            digest = message_hash(messages)
            if (
                status != 200
                or digest in hashes
                or set(msg) != {"content", "role"}
                or msg["role"] != "user"
            ):
                raise ValueError("Invalid or repeated holdout")
            hashes.add(digest)
            rows.append(
                {
                    "sha256": digest,
                    "raw": model.text_tokens(msg["content"]),
                    "reported": check_receipt(event, spec),
                    "user_message": model.user_message(msg["content"])["tokens"],
                }
            )
    if len(rows) != 6:
        raise ValueError("Incomplete holdout set")
    return rows


def message_hash(messages):
    return hashlib.sha256(
        json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load_records(directory, spec, fetch):
    with open_archive(directory, spec, fetch) as archive:

        def read(name):
            return archive.extractfile(name).read()

        for member in archive.getmembers():
            if "/attempts/" not in member.name or not member.name.endswith(".json"):
                continue
            record = json.loads(read(member.name))
            prefix = (
                member.name.split("/attempts/")[0]
                + "/"
                + record["trace"]
                + "/attempt-1."
            )
            request = json.loads(read(prefix + "request.json"))
            body = request["body"]
            if body != record["task"]["body"]:
                raise ValueError(f"Request mismatch on {prefix}")
            messages = request_messages(request, spec)
            responses = spec.get("protocol") == "responses"
            token_field = "input_tokens" if responses else "prompt_tokens"
            reported = (record.get("usage") or {}).get(token_field)
            try:
                stream = read(prefix + "body.txt")
            except KeyError:
                if (
                    record["status"] not in ("interrupted", "failed")
                    or reported is not None
                ):
                    raise
                yield None
                continue
            events = stream_usage(stream, responses)
            if "holdout" in spec:
                if len(events) != 1 or check_receipt(events[0], spec) != reported:
                    raise ValueError(f"Unexpected usage record on {prefix}")
            if reported is None and not events:
                yield None
                continue
            if (
                not events
                or reported is None
                or any(
                    event["usage"][token_field] != reported
                    or event["id"] != record["response_id"]
                    or event["model"] != body["model"]
                    for event in events
                )
                or record["actual_channel"]
                != spec.get("channel", "openrouter/" + spec["provider"])
                or json.loads(read(prefix + "response.json"))["status"] != 200
            ):
                raise ValueError(f"Response metadata mismatch on {prefix}")
            roles = [m["role"] for m in messages]
            if roles not in (["user"], ["system", "user"]) or any(
                set(m) != {"role", "content"} or not isinstance(m["content"], str)
                for m in messages
            ):
                raise ValueError(f"Unexpected message shape on {prefix}")
            yield record["challenge_id"], messages, reported


def score(model_id, spec, args, baseline):
    counts = Frequencies()
    prompts = {}
    checks = []
    with Counter(model_id, cache=args.cache) as model:
        for row in load_records(args.archives, spec, args.fetch):
            counts["attempts"] += 1
            if row is None:
                counts["without_input_usage"] += 1
                continue
            challenge, messages, reported = row
            digest = message_hash(messages)
            raw = sum(model.text(m["content"])["tokens"] for m in messages)
            entry = {
                "sha256": digest,
                "roles": [m["role"] for m in messages],
                "reported": reported,
                "raw": raw,
                "baseline_raw": sum(
                    baseline.text(m["content"])["tokens"] for m in messages
                ),
            }
            if len(messages) == 1:
                entry["user_message"] = model.user_message(messages[0]["content"])[
                    "tokens"
                ]
            if entry != prompts.setdefault(challenge, entry):
                raise ValueError(f"Conflicting retries for {model_id} {challenge}")
        if "holdout" in spec:
            if len(prompts) != 36:
                raise ValueError("Incomplete enrollment set")
            checks = holdouts(
                args, spec, model, {p["sha256"] for p in prompts.values()}
            )
        method = model.text("")["method"]
    if "missing_asset" in method or len({p["sha256"] for p in prompts.values()}) != len(
        prompts
    ):
        raise ValueError(f"Missing tokenizer or repeated challenge text on {model_id}")
    return {
        **spec,
        "raw_method": method,
        **counts,
        "distinct_inputs": len(prompts),
        "challenges": dict(sorted(prompts.items())),
        **({"holdout_rows": checks} if checks else {}),
    }


def summarize(rows, ids):
    selected = [rows[i] for i in ids if len(rows[i]["roles"]) == 1]
    anchor = rows["query-01"]
    baseline_frame = anchor["reported"] - anchor["baseline_raw"]
    baseline_errors = [
        abs(r["baseline_raw"] + baseline_frame - r["reported"]) for r in selected
    ]
    offsets = [r["user_message"] - r["reported"] for r in selected]
    return {
        "o200k_with_anchor_exact": baseline_errors.count(0),
        "o200k_with_anchor_total_absolute_error": sum(baseline_errors),
        "inputs": len(offsets),
        "exact": offsets.count(0),
        "total_absolute_error": sum(map(abs, offsets)),
        "max_absolute_error": max(map(abs, offsets), default=0),
    }


def other_workloads(args):
    manifest = json.loads(
        (ROOT / "tests/fixtures/hosted_probe_sources.json").read_bytes()
    )
    samples = diagnostic_texts(args.sources, manifest, args.fetch)
    muse = "meta/muse-wonder"
    spec = {
        "route": muse,
        "date": "2026-10-17",
        "sha256": "f54165927c81bcc1c3b3116f79e05ff85a5cb87234b3bc58dd13ea2d08ad73f1",
    }
    with Counter("gpt-4o") as control, Counter(muse, cache=args.cache) as model:
        baseline = [control.text(text)["tokens"] for text in samples.values()]
        observations = measured_counts(
            muse, spec, args.sources, samples, baseline, args.fetch
        )
        diagnostic = {
            key: {"reported": n, "local": model.text(samples[key])["tokens"]}
            for key, n in observations.items()
        }

    url = (
        "https://developers.cloudflare.com/ai/models/moonshotai/kimi-k3.1-pro/index.md"
    )
    data = load_source(
        args.sources / "cloudflare-moonshotai_kimi-k3.1-pro.md", url, args.fetch
    )
    if (
        hashlib.sha256(data).hexdigest()
        != "01dea5c134657ad111d6bd701ca6d3c13aa400df7d3b901573efd2587fd0b344"
    ):
        raise ValueError("Changed Cloudflare Kimi recording")
    kimi = []
    with Counter("kimi-k3.1-pro", cache=args.cache) as model:
        for section in re.split(r"^\s*--data '", data.decode(), flags=re.MULTILINE)[1:]:
            (arg,) = shlex.split("'" + section.split("\n```", 1)[0])
            req = json.loads(arg)
            if "tools" in req:
                continue
            (message,) = req["messages"]
            if message["role"] != "user":
                raise ValueError("Unexpected Cloudflare message")
            block = re.search(
                r"^```json\s*\n(.*?)^```", section, re.MULTILINE | re.DOTALL
            )
            res = json.loads(block[1])
            if req.get("stream"):
                (res,) = [r for r in res if isinstance(r, dict) and r.get("usage")]
            if req["model"] != "moonshotai/kimi-k3.1-pro" or res["model"] not in (
                req["model"],
                "kimi-k3.1-pro",
            ):
                raise ValueError("Unexpected Kimi response")
            kimi.append(
                {
                    "response_id": res["id"],
                    "effort": req.get("reasoning_effort"),
                    "reported": res["usage"]["prompt_tokens"],
                    "raw": model.text(message["content"])["tokens"],
                    "dubias_profile": model.user_message(message["content"])["tokens"],
                }
            )
    return {"muse_wonder_yfarmx": diagnostic, "kimi_cloudflare": kimi}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--sources", type=Path)
    p.add_argument(
        "--model",
        action="append",
        help="Replay selected routes only. Repeat for more IDs.",
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    specs = json.loads((ROOT / "tests/fixtures/dubias_routes.json").read_bytes())
    if args.model:
        if any(m not in specs for m in args.model):
            p.error("unknown recording set")
        with Counter("gpt-4o") as baseline:
            rows = {m: score(m, specs[m], args, baseline) for m in args.model}
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
        return
    if not args.sources:
        p.error("--sources is required for the full comparison")
    with Counter("gpt-4o") as baseline:
        models = {
            model: score(model, spec, args, baseline)
            for model, spec in specs.items()
            if not spec.get("comparison")
        }
    common = sorted(set.intersection(*(set(m["challenges"]) for m in models.values())))
    for query in common:
        if len({m["challenges"][query]["sha256"] for m in models.values()}) != 1:
            raise ValueError(f"Different inputs for common challenge {query}")
    for model in models.values():
        rows = model["challenges"]
        model["single_user_all"] = summarize(rows, rows)
        model["single_user_common"] = summarize(rows, common)
    with Counter("gpt-4o") as baseline:
        comparisons = {
            model: score(model, spec, args, baseline)
            for model, spec in specs.items()
            if spec.get("comparison")
        }
    anchor = models["qwen4-max"]["challenges"]
    for model in comparisons.values():
        rows = model["challenges"]
        for query, row in rows.items():
            if row["sha256"] != anchor[query]["sha256"]:
                raise ValueError(f"Different comparison input on {query}")
        model["single_user_all"] = summarize(rows, rows)
        model["single_user_common"] = summarize(rows, sorted(set(common) & rows.keys()))
    args.output.write_text(
        json.dumps(
            {
                "common_challenges": common,
                "models": models,
                "comparison_routes": comparisons,
                "independent": other_workloads(args),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
