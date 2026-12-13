"""Local media references. These check arithmetic and adapters, not hosted billing.

The native code uses integer square roots and divisions. Here we search whole
grid lines, apply exact rational scale factors and compare with hand examples.
The budgets and model selections are deliberately independent of the registry.
"""

import base64
from fractions import Fraction
from math import ceil, floor

from common import FIXTURES, expect, rejects, require


def boundary(side, other, budget):
    """Last whole cell along side for which the unsnapped area still fits."""

    def fits(k):
        return k * k * other <= budget * side

    lo, hi = 0, 1
    while fits(hi):
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def cells(sides, stride):
    x, y = sides
    return ceil(Fraction(x, stride)) * ceil(Fraction(y, stride))


def tile_count(w, h, base, rate):
    scale = min(1, Fraction(2048, max(w, h)), Fraction(768, min(w, h)))
    return base + rate * cells((max(1, floor(n * scale)) for n in (w, h)), 512)


def patch_count(w, h, edge, budget, price):
    scale = min(1, Fraction(edge, max(w, h)))
    # The edge fit rounds half pixels up before the grid constraint.
    x, y = (max(1, floor(n * scale + Fraction(1, 2))) for n in (w, h))
    patches = cells((x, y), 32)
    if budget and patches > budget:
        bound = min(
            Fraction(32 * boundary(x, y, budget), x),
            Fraction(32 * boundary(y, x, budget), y),
        )
        require(0 < bound <= 1, "inconsistent scale")
        patches = cells((max(1, floor(n * bound)) for n in (x, y)), 32)
        require(patches <= budget, "independent resize exceeds its patch budget")
    if patches > 30_000:
        return None
    return ceil(patches * Fraction(price, 100))


def openai_media():
    from tocolo import Counter

    # https://developers.openai.com/api/docs/guides/images-vision
    # Corners around discontinuities in tile size, patch budget and edge fit.
    cuts = (1, 31, 32, 33, 512, 513, 768, 1537, 2048, 6000, 65536, 2**32 - 1)
    sizes = {(x, y) for x in cuts for y in cuts}
    for w, h in (
        (1536, 3074), (37632, 75313), (1659, 1659), (3311, 3311),
        (8800, 1221), (4356, 5625), (10400, 4771), (6400, 4800), (480590, 3289),
    ):
        for y in (h - 1, h, h + 1):
            sizes.update(((w, y), (y, w)))
    tiles = [
        ("gpt-4o", 85, 170), ("gpt-4o-mini", 2833, 5667),
        ("gpt-5", 70, 140), ("o3", 75, 150),
    ]
    # Model, detail, long edge, patch budget (zero means no resize), cost in hundredths.
    patches = [
        ("gpt-4.1-mini", "auto", 2048, 6144, 162),
        ("gpt-5.2", "high", 2048, 6144, 120),
        ("gpt-5.4", "low", 2048, 6144, 120),
        ("gpt-5.4", "auto", 2048, 2500, 120),
        ("gpt-5.4", "original", 6000, 10000, 120),
        ("gpt-5.5", "auto", 6000, 10000, 120),
        ("gpt-5.5", "high", 2048, 2500, 120),
        ("gpt-5.5", "low", 512, 0, 120),
        ("gpt-5.6-sol", "high", 2048, 2500, 120),
        ("gpt-5.6-sol", "original", 65535, 0, 120),
        ("gpt-6-astra", "high", 65535, 2500, 120),
        ("gpt-6-astra", "original", 65535, 0, 120),
        ("gpt-6.3-astra", "auto", 65535, 0, 120),
    ]
    images = rejected = 0
    for model, base, rate in tiles:
        with Counter(model) as counter:
            for w, h in sorted(sizes):
                expected = tile_count(w, h, base, rate)
                expect(counter.image(w, h, "high"), {"tokens": expected, "quality": "formula"})
                expect(counter.image(w, h, "low"), {"tokens": base})
                images += 2
    for model, detail, edge, budget, price in patches:
        quality = "estimate" if model == "gpt-6.3-astra" else "formula"
        with Counter(model) as counter:
            for w, h in sorted(sizes):
                expected = patch_count(w, h, edge, budget, price)
                if expected is None:
                    rejects(lambda: counter.image(w, h, detail), "30,000 patches")
                    rejected += 1
                else:
                    result = counter.image(w, h, detail)
                    expect(result, {"tokens": expected, "quality": quality, "unit": "tokens"})
                    images += 1
    return {"images": images, "rejections": rejected}


def grid(w, h, budget):
    return boundary(w, h, budget) * boundary(h, w, budget) or budget


def blank_page(box, *, parent="", extra=()):
    """A one-page PDF for box inheritance and indirect-object tests."""
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [3 0 R] /Count 1 {parent} >>",
        f"<< /Type /Page /Parent 2 0 R /Resources << >> {box} >>",
        *extra,
    ]
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n{obj}\nendobj\n".encode())
    start = len(data)
    size = len(objects) + 1
    data.extend(f"xref\n0 {size}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(data)


def gemini_media(cache):
    from tocolo import Counter

    # https://ai.google.dev/gemini-api/docs/media-resolution
    a4 = "/MediaBox [0 0 595 842]"
    letter = "/MediaBox [0 0 612 792]"
    pages = [
        ((FIXTURES / "two-pages.pdf").read_bytes(), 1040),
        (blank_page(a4), 532),
        (blank_page("", parent=a4), 532),
        (blank_page(letter, parent=a4), 520),
        (blank_page("/MediaBox [0 0 595 4 0 R]", extra=["842"]), 532),
        (blank_page("/MediaBox 4 0 R", extra=["[-123 123 472 965]"]), 532),
        (blank_page("/MediaBox [0 0 0 100]"), 560),
    ]
    images = videos = pdfs = audio = requests = rejected = 0
    png = (FIXTURES / "square.png").read_bytes()
    data = base64.urlsafe_b64encode(png).rstrip(b"=").decode("ascii")
    image = {"inlineData": {"mimeType": "image/png", "data": data}}
    tool = {"functionResponse": {"name": "read", "response": {}, "parts": [image]}}
    levels = {"auto": 1120, "low": 280, "medium": 560, "high": 1120, "original": 2240}
    sizes = {(96, 92), (597, 566), (128, 128), (400, 301), (1280, 800), (1, 2**32 - 1)}
    for budget in set(levels.values()) | {70}:
        for x in (2, 7, 15, 23, 33, 47):
            sizes.update((x * x, budget + d) for d in (-1, 0, 1))
    sizes |= {(h, w) for w, h in sizes}
    for model in ("gemini-3-flash-preview", "gemini-4-argon"):
        with Counter(model, cache=str(cache)) as counter:
            for detail, budget in levels.items():
                for w, h in sorted(sizes):
                    expected = grid(w, h, budget)
                    expect(counter.image(w, h, detail), {"tokens": expected, "quality": "estimate"})
                    images += 1
                if detail == "original":
                    rejects(lambda: counter.video(1000, detail=detail), "image-only")
                    rejected += 1
                    continue
                for w, h in ((160, 90), (176, 144), (100, 100)):
                    frame = grid(w, h, 280 if detail == "high" else 70)
                    for ms in (0, 1, 999, 1000, 1334, 1999, 2000, 4000):
                        result = counter.video(ms, width=w, height=h, detail=detail)
                        n = max(int(ms > 0), ms // 1000)
                        expect(result, {"tokens": n * frame, "quality": "estimate"})
                        videos += 1
            for samples in (1, 639, 640, 641, 16_000, 32_001):
                result = counter.audio(samples, 16_000, "input")
                expect(result, {"tokens": ceil(Fraction(samples, 640)), "unit": "audio_tokens"})
                audio += 1
            for pdf, expected in pages:
                result = counter.pdf_bytes(pdf)
                expect(result, {"tokens": expected, "quality": "estimate", "visual_allowance": expected})
                pdfs += 1
            for level, allowance in (("LOW", 256), ("MEDIUM", 529), ("HIGH", 1089)):
                body = {
                    "generationConfig": {"mediaResolution": "MEDIA_RESOLUTION_" + level},
                    "contents": [{"parts": [image]}, {"role": "function", "parts": [tool]}],
                }
                # "read" is one token on both pinned tokenizers. Keep this
                # fixture independent of the implementation being exercised.
                total = 2 * allowance + 1
                result = counter.gemini_request_detailed(body)
                expect(
                    result,
                    {
                        "total": total,
                        "breakdown": {"images": 2 * allowance, "tools": 1, "text": 0},
                    },
                )
                expect(counter.gemini_request(body), {"tokens": total, "quality": "estimate"})
                requests += 1
    return {
        "images": images, "videos": videos, "audio": audio, "pdfs": pdfs,
        "requests": requests, "rejections": rejected,
    }
