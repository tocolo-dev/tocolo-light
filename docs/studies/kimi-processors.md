# Kimi checkpoint and hosted token counts

Choose the model identifier for the renderer your application uses. The four case-sensitive checkpoint names below select Moonshot's tokenizer and default single-user template. Lowercase route names select estimates for the corresponding deployment. Each method runs inside the application. The four checkpoints share one 2.8 MB vocabulary download, while their request templates differ. [Artifact revisions and checksums](../../data/artifacts.json)

| Identifier passed to Lexcount | Single-user profile | Tokens for `Hello` |
| --- | --- | ---: |
| `moonshotai/Kimi-K2.6`, `moonshotai/Kimi-K2.7-Code` | Released checkpoint with generation prompt | 9 |
| `kimi-k2.6`, `kimi-k2.7-code-highspeed` | Corresponding K2 checkpoint estimate | 9 |
| `kimi-k2.7-code` | Moonshot AI backend in OpenRouter recordings | 35 |
| `moonshotai/kimi-k2.7-code` | Mixed OpenRouter providers in the same archive | 36 |
| `moonshotai/Kimi-K3`, `moonshotai/Kimi-K3.1-Pro` | Released checkpoint with default maximum thinking effort | 89 |
| `kimi-k3`, `moonshotai/kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed` | Cloudflare catalog requests at default or maximum effort | 86 |
| `kimi-k3.1-pro` | OpenRouter, Moonshot AI MXFP4, reasoning effort none | 19 |

The table uses a one-token example. It illustrates the measured overhead. The recorded requests used other text. K2's checkpoint template recognizes control spellings in user content. K3 encodes user content as ordinary text in an isolated segment. For example, a message containing the literal `<think>` occupies 9 positions on the K2 checkpoints and 91 on the K3 checkpoints. Use `text` for ordinary text alone and `user_message` for one plain user message with the profile's default framing. [K2.6 template](https://huggingface.co/moonshotai/Kimi-K2.6/blob/7eb5002f6aadc958aed6a9177b7ed26bb94011bb/chat_template.jinja) · [K3.1 Pro renderer](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/encoding_k3.py)

```sh
python3 scripts/fetch_tokenizer.py moonshotai/Kimi-K3.1-Pro --cache ./tokenizers
```

```python
from lexcount import Counter

with Counter("moonshotai/Kimi-K3.1-Pro", cache="./tokenizers") as checkpoint:
    assert checkpoint.text("<think>")["tokens"] == 3
    assert checkpoint.user_message("<think>")["tokens"] == 91
    assert checkpoint.image(4096, 4096)["tokens"] == 16641
```

The external files keep Moonshot's model-specific license. The registry pins the files separately, and the Rust crate, Python wheel and npm package contain no Kimi vocabulary. [K2.6 license](https://huggingface.co/moonshotai/Kimi-K2.6/blob/7eb5002f6aadc958aed6a9177b7ed26bb94011bb/LICENSE) · [K3 license](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/LICENSE) · [K3.1 Pro license](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/LICENSE)

## How the counts were checked

- **Ordinary text and complete checkpoint requests.** Every checkpoint received the same 31 common prompts, 56 tokenizer edge cases and 50 public diagnostics. We also tested each of the 256 control spellings alone and inside mixed text, plus inputs crossing Moonshot's 25,000- and 400,000-character boundaries. After removing duplicate strings, Rust agreed with the released tokenizer and full request renderer on 659/659 strings per K2 checkpoint and 660/660 per K3 checkpoint. The extra case comes from a difference in the control sets. Across the 137 shared prompts, the original o200k_base estimator matched 61 counts (7/31 common prompts, 31/56 edge cases and 23/50 diagnostics). Each pinned Kimi tokenizer matched all 137. The report gives the two counts in fixture order for each prompt. [Per-checkpoint results](../evidence/kimi-processor-results.json)
- **Public raw-text measurements.** On the same 50 independent diagnostic strings, the local estimate matched 50/50 observed counts on each of K2.6, K2.7 Code and K3. The K3.1 Pro checkpoint comparisons use Moonshot's released software. [Independent diagnostic methodology](https://yfarmx.com/ai/models/methodology/) · [Model results](../evidence/kimi-processor-results.json)
- **Hosted request totals.** Nine distinct Cloudflare response IDs across three routes supplied input usage for the same three prompts. The service counted 85 tokens beyond ordinary text on every request. In 43 OpenRouter K2.7 Code requests, Moonshot AI and Novita each added 34 tokens in four cases. Ten other providers added 35 across 35 cases. The mixed-provider estimate matched 35/43 and overcounted the remaining eight by one token. Future route selection and reasoning settings can change the totals. [Pinned Cloudflare catalog](https://github.com/cloudflare/cloudflare-docs/tree/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models) · [Pinned OpenRouter archive](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4/runs) · [Non-thinking K3.1 Pro receipts](route-framing.md)
- **Images.** All 12 identifiers support the vision processor's embedding-position count from image dimensions alone. K2.6 and K2.7 Code have a 16,384 pre-merge patch budget. K3 and K3.1 Pro have a 65,536 budget. Each caps the input grid at 512 patches per side, fits the image, then pads to complete 2 × 2 merge groups. A 4,096 × 4,096 image occupies 4,225 positions on K2 and 16,641 on K3. Each checkpoint matched its published processor on 16 actual images and on all 768 header-dimension tests, which include very wide images and square inputs around each patch limit. The result excludes surrounding chat markup and K3's textual resolution descriptor. [Moonshot's K3.1 Pro image processor](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/kimi_k3_vision_processing.py) · [Check results](../evidence/kimi-processor-results.json)

## Reproduce the comparison

Build the Rust release library and set `LEXCOUNT_LIBRARY` to its absolute path. Provision the shared tokenizer with the command above. The comparison used Transformers 4.57.3 and tiktoken 0.14.0 with PyTorch, Pillow, NumPy, Pydantic, Jinja2 and blobfile installed. The verifier checks Moonshot's source digests before loading its tokenizer and vision code. The first run fetches public release files and published recordings. The same command works offline with populated directories and the fetch flag omitted.

```sh
python scripts/eval/verify_kimi_processors.py --cache ./tokenizers \
  --sources ./kimi-upstream --diagnostics ./public-diagnostics \
  --traces ./archived-traces --fetch --output ./kimi-results.json
```
