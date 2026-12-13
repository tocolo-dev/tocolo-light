"""Fixed, in-memory controls for direct counting endpoints. No file or network access."""

import base64
import struct
import zlib
from functools import cache

INTERLEAVED = "interleaved-thinking-2025-05-14"
SUITES = {
    "documents": ("no_file", "bitmap", "pdf_scan", "pdf_searchable", "pdf_text"),
    "pdf-detail": ("user_low", "user_high", "returned_low", "returned_high"),
    "pdf-layout": (
        "figure_only",
        "caption_near",
        "caption_far",
        "single_bar",
        "diagram_high",
        "diagram_low",
    ),
    "citations": (
        "text_off",
        "text_on",
        "custom_off",
        "custom_on",
        "pdf_off",
        "pdf_on",
        "prior_none",
        "prior_one",
        "prior_separate",
        "prior_joined",
    ),
    "tool-history": ("declaration", "one_call", "two_calls", "reversed_results"),
    "interleaved": ("ordinary", "ordinary_beta", "manual", "manual_beta"),
}
PROVIDERS = {
    "documents": ("anthropic", "openai", "gemini"),
    "pdf-detail": ("openai",),
    "pdf-layout": ("openai",),
    "citations": ("anthropic",),
    "tool-history": ("anthropic", "openai"),
    "interleaved": ("anthropic",),
}
PROBES = {
    name: {"name": name, "native": suite}
    for suite, probes in SUITES.items()
    for name in probes
}


def check(provider, suite):
    if provider not in PROVIDERS[suite]:
        raise ValueError(f"{suite} requires a direct provider from {PROVIDERS[suite]}")


def _pixels():
    # 72 x 96 1-bit grayscale. Draw the word HI with two vertical strokes per H.
    for y in range(96):
        word = 0
        for x in range(72):
            ink = 24 <= y < 72 and (
                11 <= x < 16
                or 31 <= x < 36
                or (11 <= x < 36 and 46 <= y < 51)
                or 51 <= x < 56
                or (44 <= x < 63 and (24 <= y < 29 or 67 <= y < 72))
            )
            word = (word << 1) | int(not ink)
        yield word.to_bytes(9, "big")


@cache
def _png():
    def chunk(kind, data):
        crc = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">2I5B", 72, 96, 1, 0, 0, 0, 0)
    pixels = b"".join(b"\x00" + row for row in _pixels())
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels, 0))
        + chunk(b"IEND", b"")
    )


@cache
def _pdf(kind):
    # One page, no metadata, timestamps, external references or font dependencies.
    # Rendering mode 3 makes the searchable layer invisible over the same image.
    def stream(data, spec=b""):
        return (
            b"<</Length %d %s>>\nstream\n" % (len(data), spec) + data + b"\nendstream"
        )

    if kind in ("single_bar", "diagram"):
        content = b"q 0.4 g 36 40 120 280 re f "
        if kind == "diagram":
            content += b"232 40 120 390 re f "
        content += b"1 w 36 40 m 352 40 l S Q"
    elif kind in ("figure_only", "caption_near", "caption_far"):
        content = b"q 144 0 0 192 66 66 cm /PageScan Do Q\n"
        if kind != "figure_only":
            y = 270 if kind == "caption_near" else 520
            content += b"BT /F1 12 Tf 66 %d Td (Lab notes) Tj ET" % y
    else:
        scan = kind != "pdf_text"
        content = b"q 432 0 0 576 0 0 cm /PageScan Do Q\n" if scan else b""
        if kind != "pdf_scan":
            content += b"BT /F1 42 Tf %d Tr 66 144 Td (HI) Tj ET" % (3 if scan else 0)
    scan = b"/PageScan Do" in content
    image = b"/XObject <</PageScan 6 0 R>>" if scan else b""
    objects = [
        b"<</Type /Catalog /Pages 2 0 R>>",
        b"<</Type /Pages /Kids [3 0 R] /Count 1>>",
        b"<</Type /Page /Parent 2 0 R /MediaBox [0 0 432 576] /Contents 4 0 R "
        b"/Resources <</Font <</F1 5 0 R>> " + image + b">>>>",
        stream(content),
        b"<</Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding>>",
    ]
    if scan:
        objects.append(
            stream(
                b"".join(_pixels()),
                b"/Type /XObject /Subtype /Image "
                b"/Width 72 /Height 96 /BitsPerComponent 1 /ColorSpace /DeviceGray",
            )
        )
    doc = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    xref = [b"0000000000 65535 f \n"]
    for i, obj in enumerate(objects, 1):
        xref.append(b"%010d 00000 n \n" % len(doc))
        doc.extend(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    start = len(doc)
    doc.extend(b"xref\n0 %d\n" % len(xref) + b"".join(xref))
    doc.extend(
        b"trailer\n<</Size %d /Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n"
        % (len(xref), start)
    )
    return bytes(doc)


def _part(provider, name):
    bitmap = name == "bitmap"
    mime = "image/png" if bitmap else "application/pdf"
    data = base64.b64encode(_png() if bitmap else _pdf(name)).decode("ascii")
    if provider == "gemini":
        return {"inlineData": {"mimeType": mime, "data": data}}
    if provider == "anthropic":
        return {
            "type": "image" if bitmap else "document",
            "source": {"type": "base64", "media_type": mime, "data": data},
        }
    url = f"data:{mime};base64,{data}"
    if bitmap:
        return {"type": "input_image", "image_url": url}
    return {"type": "input_file", "filename": "sample.pdf", "file_data": url}


def _documents(provider, model, name):
    prompt = "Read the sample."
    parts = [] if name == "no_file" else [_part(provider, name)]
    if provider == "gemini":
        return {"contents": [{"role": "user", "parts": [*parts, {"text": prompt}]}]}
    if provider == "anthropic":
        return {
            "model": model,
            "messages": [
                {"role": "user", "content": [*parts, {"type": "text", "text": prompt}]}
            ],
        }
    return {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}, *parts],
            }
        ],
    }


def _history_citations(model, label):
    """Keep the document, answer and follow-up fixed. Vary only prior references."""
    lines = ["Doors open at nine.", "Last entry is at four."]
    doc = {
        "type": "document",
        "title": "Entry hours",
        "source": {
            "type": "content",
            "content": [{"type": "text", "text": s} for s in lines],
        },
        "citations": {"enabled": True},
    }
    refs = [
        {
            "type": "content_block_location",
            "document_index": 0,
            "document_title": doc["title"],
            "start_block_index": i,
            "end_block_index": i + 1,
            "cited_text": text,
        }
        for i, text in enumerate(lines)
    ]
    answer = [{"type": "text", "text": t} for t in ("Open at nine. ", "Enter by four.")]
    if label == "prior_joined":
        answer[0]["citations"] = refs
    elif label != "prior_none":
        answer[0]["citations"] = refs[:1]
        if label == "prior_separate":
            answer[1]["citations"] = refs[1:]
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [doc, {"type": "text", "text": "What are the hours?"}],
            },
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Translate that to Korean."},
        ],
    }


def _citations(model, name):
    if name.startswith("prior_"):
        return _history_citations(model, name)
    kind, flag = name.split("_")
    lines = ["The library opens at nine.", "토요일에는 오후 네 시에 닫습니다."]
    if kind == "pdf":
        doc = _part("anthropic", "pdf_searchable")
    else:
        if kind == "text":
            source = {
                "type": "text",
                "media_type": "text/plain",
                "data": " ".join(lines),
            }
        else:
            source = {
                "type": "content",
                "content": [{"type": "text", "text": s} for s in lines],
            }
        doc = {"type": "document", "source": source}
    doc.update(title="Notes", citations={"enabled": flag == "on"})
    return {
        "model": model,
        "messages": [
            {"role": "user", "content": [doc, {"type": "text", "text": "Summarize."}]}
        ],
    }


def _detail(model, name):
    source, detail = name.split("_")
    part = {**_part("openai", "pdf_scan"), "detail": detail}
    body = _documents("openai", model, "no_file")
    if source == "user":
        body["input"][0]["content"].append(part)
    else:
        body["input"].extend(
            [
                {
                    "type": "function_call",
                    "name": "read_file",
                    "call_id": "call_a",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_a", "output": [part]},
            ]
        )
    return body


def _history(provider, model, name):
    question = "Which color is in each bin?"
    schema = {
        "type": "object",
        "properties": {"bin": {"type": "integer"}},
        "required": ["bin"],
    }
    spec = {"name": "bin_color", "description": "Look up one bin."}
    n = {"one_call": 1, "two_calls": 2, "reversed_results": 2}.get(name, 0)
    uses, replies = [], []
    for i, color in enumerate(["Red.", "Blue."][:n], 1):
        ref = f"call_bin{i}"
        if provider == "anthropic":
            uses.append(
                {
                    "type": "tool_use",
                    "id": ref,
                    "name": "bin_color",
                    "input": {"bin": i},
                }
            )
            replies.append(
                {"type": "tool_result", "tool_use_id": ref, "content": color}
            )
        else:
            uses.append(
                {
                    "type": "function_call",
                    "call_id": ref,
                    "name": "bin_color",
                    "arguments": f'{{"bin":{i}}}',
                }
            )
            replies.append(
                {"type": "function_call_output", "call_id": ref, "output": color}
            )
    if name == "reversed_results":
        replies.reverse()
    user = {"role": "user", "content": question}
    if provider == "openai":
        return {
            "model": model,
            "input": [user, *uses, *replies],
            "tools": [{"type": "function", **spec, "parameters": schema}],
        }
    messages = [user]
    if uses:
        messages.extend(
            [
                {"role": "assistant", "content": uses},
                {"role": "user", "content": replies},
            ]
        )
    body = {
        "model": model,
        "messages": messages,
        "tools": [{**spec, "input_schema": schema}],
    }
    if name.startswith("manual"):
        body["thinking"] = {"type": "enabled", "budget_tokens": 2048}
    if name.endswith("_beta"):
        body["betas"] = [INTERLEAVED]
    return body


def request(provider, model, probe):
    name = probe["name"]
    suite = probe.get("native")
    if name not in SUITES.get(suite, ()) or probe.keys() != {"name", "native"}:
        raise ValueError("unrecognized direct probe")
    check(provider, suite)
    if suite == "documents":
        return _documents(provider, model, name)
    if suite == "pdf-detail":
        return _detail(model, name)
    if suite == "pdf-layout":
        file = "diagram" if name.startswith("diagram_") else name
        body = _documents(provider, model, file)
        part = body["input"][0]["content"][-1]
        part["detail"] = "low" if name == "diagram_low" else "high"
        return body
    if suite == "citations":
        return _citations(model, name)
    return _history(provider, model, name)
