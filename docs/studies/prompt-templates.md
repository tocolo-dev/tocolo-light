# Raw text and single-user prompt accuracy

Lexcount reproduced **495 of 499** archived marginal token counts after applying a published single-user chat template. Raw text alone matched **455 of 499** and the previous generic tokenizer matched **98 of 499**. The ten routes received the same 50 diagnostic strings. One measurement for Qwen Omni was flagged corrupt by the source. These measurements count the change in request size attributable to user content. [YFarmX AI Fingerprinting methodology](https://yfarmx.com/ai/models/methodology/) · [Per-model comparisons, digests and source templates](../evidence/prompt-template-results.json)

| Route | Raw matches | With template |
| --- | ---: | ---: |
| NVIDIA Nemotron 3.5 Content Safety | 28/50 | 50/50 |
| Qwen 3.6 Flash and Plus, 3.7 Flash, Max and Plus, 3.8 Flash and Max | 48/50 each | 50/50 each |
| Qwen 3.6 35B A3B | 46/50 | 48/50 |
| Qwen 3.8 Omni Flash | 45/49 | 47/49 |

Qwen’s templates trim user content. That accounts for the residuals on two prompts ending in spaces. NVIDIA’s classifier trims the text and inserts it immediately after a space in its policy prompt. Encoding that boundary changes how many tokens the message contributes. The remaining four misses across the two Qwen routes were on the Hindi and Thai prompts, with undercounts of five and four tokens respectively. [Per-prompt residuals](../evidence/prompt-template-results.json)

The evaluator renders each complete checkpoint prompt, including the default generation prefix, then encodes it locally. It subtracts the local rendered length of a one-character control and adds one. We used `x` consistently. YFarmX describes its control as one character and does not specify which character. Only marginal counts are available for this replay. There is no fitted per-route offset. For closed Qwen routes, the public family template is a candidate. Rust’s `Counter::text` counts the supplied string verbatim. Version 1.16.0 adds `Counter::user_message` for the complete default prompt. [Library entry points and independent request totals](user-messages.md) [Evaluator](../../scripts/eval/score_prompt_templates.py)

## Cross-check against the Thinking Machines SDK

For each of eight models, we compared the provisioned Rust counter with the named renderer’s `encode_ordinary` implementation in tml-renderers 0.5.0. Both received the same 31 application prompts, 56 edge cases and 50 diagnostic strings. Local counts agreed on all **1,096 of 1,096** model/prompt pairs. The generic baseline agreed on 320. The eight IDs are listed below. They share some tokenizers, so these are eight integration checks on 137 distinct inputs. They establish agreement with the SDK’s ordinary-text segmentation on this corpus. Hosted APIs add their own formatting. [Thinking Machines SDK](https://pypi.org/project/tml-renderers/0.5.0/) · [All eight results and renderer names](../evidence/renderer-text-results.json)

- `deepseek-flash` and `glm-5.3-flash`
- `kimi-k3.1-pro`
- `nvidia/nemotron-3-ultra-550b-a55b` and `nvidia/nemotron-3.5-super-vl-120b-a12b`
- `qwen3.6-35b-a3b`, `qwen3.8-flash` and `qwen3.8-max`

Build the release library, set `LEXCOUNT_LIBRARY` and provision the listed tokenizers. The template comparison used Transformers 5.26.0. The first run can fetch public archived measurements and pinned templates. Subsequent runs can omit `--fetch`.

```sh
python scripts/eval/score_prompt_templates.py --cache ./tokenizers --sources ./sources --fetch --output ./prompt-template-results.json
python scripts/eval/verify_renderer_text.py --cache ./tokenizers --sources ./sources --fetch --output ./renderer-text-results.json
```
