# Estimating KT Mi:dm K 3.0 Pro

[KT](https://tokenfactory.kt.com/models/kt/midm-k-3.0-pro) lists `kt/midm-k-3.0-pro` as a text-only reasoning preview released on October 30, 2026, with a 261,795-token context. We found no published KT 3.0 tokenizer. The [OpenRouter endpoint](https://openrouter.ai/api/v1/models/kt/midm-k-3.0-pro/endpoints) labels its tokenizer “Other”.

The estimate uses the [Nemotron 3 Super 120B A12B tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/tree/2dc98e2afe4face0e4ce40972a915c45368bd34a) when installed. KT and NVIDIA describe a similar 120B model with 12B active parameters and a mixture of Mamba, attention and MoE layers. This helped choose among tied candidates. Model lineage and tokenizer identity remain unconfirmed.

Install the candidate with `tocolo --cache ./tokenizers cache install kt/midm-k-3.0-pro`. Check the method on `tocolo --cache ./tokenizers text kt/midm-k-3.0-pro "한국어 입력"`. With the file present the count is 4 and the method starts with `partial:tokenizer.json:`. Without it Tocolo falls back to an OpenAI encoding. Both paths return estimates. Strict text mode rejects the route.

## Evidence and limits

Gabriel Voicu's [groundtruth recordings](https://github.com/ngvoicu/groundtruth/tree/4e9cc31fb66b01b7e2a6f7ec4bd2781ace806fbc/results/openrouter-2026-11-18) contain 89 successful KT calls on November 18, 2026. Repeated calls reduce to 44 distinct inputs. We reconstructed the developer text from the [published generator](https://github.com/ngvoicu/groundtruth/blob/5977b0b94f07342a83789736048b1ff48b721ce1/src/prefix.ts), run salt and sample name. Every request used numbered lines of English filler and the same short user question.

We subtracted the two raw text lengths from reported input usage and estimated the typical difference with the lower median of 28 examples. For the candidate this difference stayed at 365 across those examples, 15 held-out prompts of similar length and one shorter control. The long control yielded 9,175 + 7 raw tokens against 9,547 reported. The shorter one yielded 2,792 + 7 against 3,164. **Never add 365 to a user message.** The measurements include a specific OpenRouter Responses request format and any provider processing.

Twenty-five local tokenizer configurations reproduced all 44 differences. They included several NVIDIA and Mistral tokenizers. These candidates also agreed on all 128 [Korean study strings](korean-tokenizers.md), 32 extra examples and 11,172 individual modern Hangul syllables. The Mi:dm 2.0 Base tokenizer differed on 117 of the 128 strings. These comparisons are local. The recordings contain no Korean text, short conversational requests, tool calls or code. Keep KT 3.0 outside the verified Korean raw-count totals.

## Replay the selected candidate

Install the [Python package](../application.md) from this checkout and use Python 3.11 or later with Hugging Face Tokenizers 0.22.2, 0.23.2 or 0.23.3. The first command lists each file's expected SHA-256, destination and source. Supply the listed files before the second command. The script reads the generator as data, verifies each digest and compares the installed Tocolo counter with the reference tokenizer offline.

```sh
python3 scripts/eval/verify_groundtruth.py --list-sources
python3 scripts/eval/verify_groundtruth.py
```
