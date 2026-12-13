"""Measure default text-only conversation framing from pinned checkpoint templates.

Use the environment and --sources directory from verify_user_messages.py.
The default action compares the complete table to the checked-in JSON.
No model weights or generation are needed.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median_low

from jinja2 import TemplateError
from tokenizers.pre_tokenizers import Metaspace
from hf_reference import hf_tokenizer
from verify_user_messages import ROOT, SCALAR_STYLES, load_template

PROBES = ("X", "Blue science", "한글", "1983", "A.")
ROLES = {"s": "system", "u": "user", "a": "assistant"}
DEST = ROOT / "data/chat_frames.json"
FIXTURE = ROOT / "tests/fixtures/history_chat.json"
DIALOGUE = [
    {"role": "user", "content": "도서관은 몇 시에 열어요?"},
    {"role": "assistant", "content": "오전 9시에 문을 엽니다."},
    {"role": "user", "content": "And on Saturdays?"},
]
DEVELOPER = {"role": "developer", "content": "Keep answers short."}
SYSTEM = {"role": "system", "content": "Reply in the user's language."}
CONTROLS = {
    "plain": DIALOGUE,
    "system": [{**DEVELOPER, "role": "system"}, *DIALOGUE],
    "developer": [*DIALOGUE[:2], DEVELOPER, DIALOGUE[-1]],
    "prior_reasoning": [
        DIALOGUE[0],
        {**DIALOGUE[1], "reasoning_content": "Check today's hours."},
        DIALOGUE[2],
    ],
    "late_system": [*DIALOGUE[:2], SYSTEM, DIALOGUE[-1]],
    "both": [SYSTEM, DEVELOPER, *DIALOGUE],
}


def measure_field(template, settings, encode, field):
    """Accept an optional field only for consistent text handling and overhead."""

    def render(turns, text=None):
        roles = {**ROLES, "d": "system" if field == "late_system" else "developer"}
        msgs = []
        for r in turns:
            if r == "d" and text is None:
                continue
            msg = {"role": roles[r], "content": text if r == "d" else "The library is open."}
            if r == "a" and field == "prior_reasoning" and text is not None:
                msg["reasoning_content"] = text
            msgs.append(msg)
        return template.render(
            messages=msgs, tools=None, documents=None,
            add_generation_prompt=True, **settings,
        )

    prompts = {
        "developer": ("duau", "uadu", "sduau", "suadu"),
        "late_system": ("uadu", "udau", "uaudu"),
        "prior_reasoning": ("uau", "suau"),
    }[field]
    samples = []
    try:
        for turns in prompts:
            base = encode(render(turns))
            for text in ("교통 정보", "A sentence.", "1983", "Test1"):
                prompt = render(turns, text)
                retains = text in prompt
                samples.append((retains, encode(prompt) - base - (encode(text) if retains else 0)))
    except TemplateError:
        return None
    if len(set(samples)) != 1 or samples[0][1] < 0:
        return None
    retains, extra = samples[0]
    return {"text": retains, "extra": extra}


def measure(template, encode, special, *, metaspace):
    """Separate the default prompt, the caller's system prompt and message headers."""

    def render(turns, values):
        return template.render(
            messages=[{"role": ROLES[r], "content": values[r]} for r in turns],
            tools=None,
            documents=None,
            add_generation_prompt=True,
            **special,
        )

    markers = {role: f"Marker{role}84" for role in ROLES}
    try:
        prompt = render("suau", markers)
        without = render("uau", markers)
    except TemplateError:
        return None
    # A null system charge means the template demonstrably discards a supplied
    # instruction, e.g. Phi-4-reasoning. Never infer it from the token count.
    ignored = prompt == without
    if ignored and markers["s"] in prompt:
        return None
    edges = {}
    for role, marker in markers.items():
        if ignored and role == "s":
            continue
        left, found, right = prompt.partition(marker)
        if not found:
            return None
        # Punctuation can share a token with a trailing newline. A space
        # before the first word can also change its encoding.
        before = " " if left.endswith(" ") else ""
        # Metaspace may inject a word boundary at the start of a standalone
        # string. Keep a preceding newline when it changes the first token.
        if metaspace and left.endswith("\n"):
            before = "\n"
        after = right[: len(right) - len(right.lstrip(" \n"))]
        if before or after:
            edges[ROLES[role]] = [before, after]

    def overhead(turns):
        samples = []
        for text in PROBES:
            try:
                prompt = render(turns, dict.fromkeys(ROLES, text))
            except TemplateError:
                return None
            size = encode(prompt)
            for r in turns:
                if r == "s" and ignored:
                    if prompt != render(turns[1:], dict.fromkeys(ROLES, text)):
                        return None
                    continue
                left, right = edges.get(ROLES[r], ("", ""))
                size -= encode(left + text + right)
            samples.append(size)
        return median_low(samples)

    first = overhead("u")
    pair = overhead("uau")
    supplied = overhead("su")
    if None in (first, pair, supplied):
        return None
    # Some renderers require alternating roles.
    if (repeat := overhead("uu")) is not None:
        user = repeat - first
    elif (answer := overhead("ua")) is not None:
        user = pair - answer
    else:
        return None
    assistant = pair - first - user
    base = first - user
    system = supplied - user
    if min(user, assistant, base, system) < 0:
        return None

    # Do not extrapolate if short probes disagree with longer histories.
    for prefix, start in [("", base), ("s", system)]:
        for n in (2, 3):
            measured = overhead(prefix + "ua" * n + "u")
            predicted = start + user + n * (user + assistant)
            if measured is None or abs(measured - predicted) > 1:
                return None
    frame = dict(base=base, system=None if ignored else system, user=user, assistant=assistant)
    if edges:
        frame["edges"] = edges
    return frame


def generate(cache, sources, fetch):
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    frames = {}
    controls = {}
    digest = hashlib.sha256()
    for repo, pin in sorted(pins.items()):
        profile = pin.get("user_template", {})
        if (
            profile.get("style") not in SCALAR_STYLES | {"qwen"}
            or repo not in profile["models"]
        ):
            continue
        template, _, special = load_template(repo, pin, sources, fetch)
        settings = {"bos_token": "<bos>", "eos_token": None, **special}
        path = cache / pin["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError(f"Tokenizer digest mismatch for {repo}")
        tokenizer = hf_tokenizer(path, pin)
        tokenizer.no_padding()
        tokenizer.no_truncation()

        def encode(text):
            return len(tokenizer.encode(text, add_special_tokens=False).ids)

        frame = measure(
            template, encode, settings,
            metaspace=isinstance(tokenizer.pre_tokenizer, Metaspace),
        )
        if frame is None:
            print("No stable frame for", repo)
            continue
        for extra in ("developer", "prior_reasoning", "late_system"):
            slot = measure_field(template, settings, encode, extra)
            if slot is not None:
                frame[extra] = slot
        frames[repo] = frame
        controls[repo] = [
            encode(
                template.render(
                    messages=messages,
                    tools=None,
                    documents=None,
                    add_generation_prompt=True,
                    **settings,
                )
            )
            if field == "plain" or field in frame or (field == "both" and "developer" in frame)
            else None
            for field, messages in CONTROLS.items()
        ]
        for part in (
            repo,
            pin["sha256"],
            profile["sha256"],
            profile["style"],
            "trim" if profile.get("trim") else "preserve",
            profile.get("tokenizer_config_sha256", ""),
            pin.get("pattern", ""),
        ):
            digest.update(part.encode() + b"\0")
    return digest.hexdigest(), frames, controls


def write_table(path, header, field, rows):
    # One checkpoint per line keeps changes reviewable.
    lines = [f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in rows.items()]
    prefix = json.dumps(header, ensure_ascii=False, indent=2).removesuffix("\n}")
    path.write_text(
        prefix + f',\n  "{field}": {{\n' + ",\n".join(lines) + "\n  }\n}\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="Stage both files here for review")
    args = parser.parse_args()
    digest, frames, counts = generate(args.cache, args.sources, args.fetch)
    for path, header, field, rows in (
        (DEST, {"sources_sha256": digest}, "frames", frames),
        (FIXTURE, {"messages": list(CONTROLS.values())}, "counts", counts),
    ):
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_table(args.output_dir / path.name, header, field, rows)
        elif json.dumps(json.loads(path.read_bytes()), sort_keys=True) != json.dumps(
            {**header, field: rows}, sort_keys=True
        ):
            raise ValueError(f"{path.name} changed. Inspect --output-dir before updating.")
    print(len(frames), "measured checkpoint profiles")


if __name__ == "__main__":
    main()
