# Count a default single-user prompt

Use `Counter::user_message` in Rust, `Counter.user_message` in Python or `Counter.userMessage` in Node to count the complete input that the pinned checkpoint template builds from one user string. For checkpoint templates, the count includes the generation prompt and any default system or policy text. User-supplied system messages, tools, prior turns and attachments require different serialization. [All supported identifiers](models.md#single-user-prompts)

```sh
python3 scripts/fetch_tokenizer.py qwen3.8-max --cache ./tokenizers
lexcount --cache ./tokenizers user-message qwen3.8-max 'What are the three laws of thermodynamics?'
```

For Gemini 4 Argon, Carbon and Hydrogen, this operation estimates the full size of one user message on the measured Google Vertex route. It includes the observed whitespace handling and 31-token frame. An empty string is rejected. The raw-text operation preserves whitespace and excludes that frame. [Gemini measurements and examples](gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary)

A prepared counter works offline. Each model uses the same tokenizer file as raw text. The message operation requires that file. It checks the pinned template capability and returns an error for models without it. The result gives the template digest and tokenizer method. The published Qwen checkpoint ID returns exact quality for its pinned template. Hosted routes return estimates, including routes reached through a checkpoint family mapping.

## Independent absolute request counts

Cloudflare publishes two identical, text-only user inputs across each of three Qwen routes. The table shows reported input usage and the corresponding local result. Each pair is ordered by the thermodynamics question followed by the recursion question. [Qwen 3.7 Max examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.7-max/) · [Qwen 3.7 Plus examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.7-plus/) · [Qwen 3.8 Max examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.8-max/)

| Route | Local raw text | Local complete prompt | Reported input tokens |
| --- | ---: | ---: | ---: |
| Qwen 3.7 Max | 9, 11 | 19, 21 | 19, 21 |
| Qwen 3.7 Plus | 9, 11 | 19, 21 | 19, 21 |
| Qwen 3.8 Max | 9, 11 | 61, 63 | 57, 59 |

For Qwen 3.8 Max, both recorded totals were four below the default public checkpoint rendering. Both the checkpoint and hosted route registered a two-token increase between questions. This illustrates the difference between matching a change in usage and predicting the entire request. The implementation retains the published default configuration. [Per-request evidence](user-message-results.json) · [Ten-route marginal comparison](prompt-templates.md)

## Implementation and verification

Qwen’s default template strips surrounding whitespace, places the user’s text between role markers, then opens the assistant turn. The NVIDIA classifier inserts the stripped content into its policy prompt, following a literal space. For repeated counts, Rust encodes the region containing the payload and its adjacent delimiters. The fixed count outside that region comes from the pinned template and tokenizer. No Jinja renderer is needed at runtime. Literal role markers present in the user's text follow the checkpoint tokenizer’s own matching rules. Qwen rejects a standalone tool response according to the upstream template. [Rust implementation](../src/message.rs) · [Template and tokenizer pins](../data/artifacts.json)

All 13 IDs were compared with the complete Jinja-rendered prompt encoded by the Hugging Face tokenizer on 137 shared inputs plus 44 template edge cases apiece. The checks include empty input, embedded NUL, every Python whitespace character, combining marks and rejection behavior. Across five pinned checkpoints we also checked all 6,533 added-token literals individually. [Per-suite counts, reference vectors and sources](user-message-results.json)

Build the native release library and set `LEXCOUNT_LIBRARY` to its absolute path. For the independent replay install Transformers 5.26.0, tokenizers, Jinja2 and their dependencies, and provision the five tokenizer files. The first run can fetch the pinned upstream templates, public diagnostic prompts and gateway examples. Omit `--fetch` for a subsequent offline replay.

```sh
for model in Qwen/Qwen3.5-35B-A3B qwen3.6-35b-a3b qwen3.8-max qwen3.8-flash nvidia/nemotron-3.5-content-safety; do
  python3 scripts/fetch_tokenizer.py "$model" --cache ./tokenizers
done
python3 scripts/verify_user_messages.py --cache ./tokenizers --sources ./sources --fetch --output ./user-message-results.json
```
