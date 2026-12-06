# Comparing the original 152 identifiers on the same prompts

Every identifier received 31 application prompts, 56 edge cases and 50 diagnostic strings. Each cell gives exact matches over scored inputs, followed by the number matched by the original generic estimator in parentheses. A dash means that this source had no usable reference for the model. The two diagnostic columns use the same strings and different sources for the expected counts.

Checkpoint and SDK agreement tests the selected local tokenizer. Hosted observations can include provider preprocessing. The application counts labeled hosted are recorded OpenAI input usage after the six-token request frame was removed. Some diagnostic observations also informed model selection. The raw reports include weighted errors and individual predictions. [Application prompts](../evidence/common-prompt-results.json) · [Edge cases](../evidence/tokenizer-edge-results.json) · [Diagnostics](../evidence/hosted-probe-results.json) · [Independent held-out checks](proxy-coverage.md)

| Model ID | Application and edge reference | Application | Edge cases | Diagnostics, checkpoint / SDK | Diagnostics, hosted |
| --- | --- | ---: | ---: | ---: | ---: |
| `MiniMax-M2.5-highspeed` | Checkpoint | 31/31 (2) | 56/56 (33) | 50/50 (24) | — |
| `MiniMax-M2.7-highspeed` | Checkpoint | 31/31 (2) | 56/56 (33) | 50/50 (24) | — |
| `MiniMax-M3.1-Flash` | Checkpoint | 31/31 (2) | 56/56 (33) | 50/50 (24) | — |
| `MiniMax-M4` | — | — | — | — | — |
| `amazon.nova-2-lite-v1:0` | — | — | — | — | 29/50 (26) |
| `amazon.nova-lite-v1:0` | — | — | — | — | 9/50 (9) |
| `amazon.nova-micro-v1:0` | — | — | — | — | 9/50 (9) |
| `amazon.nova-pro-v1:0` | — | — | — | — | 9/50 (9) |
| `c4ai-aya-expanse-32b` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `c4ai-aya-vision-32b` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `codestral-2508` | — | — | — | — | 50/50 (10) |
| `codestral-latest` | — | — | — | — | — |
| `command-a-03-2025` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `command-a-plus-05-2026` | Provider SDK | 31/31 (0) | 56/56 (30) | 50/50 (22) | — |
| `command-a-reasoning-08-2025` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `command-a-translate-08-2025` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `command-a-vision-07-2025` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `command-r-08-2024` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | 47/49 (12) |
| `command-r-plus-08-2024` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | 47/49 (12) |
| `command-r7b-12-2024` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | 48/50 (12) |
| `command-r7b-arabic-02-2025` | Provider SDK | 31/31 (0) | 56/56 (20) | 50/50 (12) | — |
| `deepseek-flash` | Checkpoint | 31/31 (0) | 56/56 (27) | 50/50 (21) | — |
| `deepseek-v4-flash-vision-exp` | Checkpoint | 31/31 (0) | 56/56 (27) | 50/50 (21) | 50/50 (21) |
| `gemini-2.5-flash-image` | — | — | — | — | 48/50 (8) |
| `gemini-3-pro-image` | — | — | — | — | — |
| `gemini-3.1-flash-image` | — | — | — | — | 42/44 (6) |
| `gemini-3.1-flash-lite-image` | — | — | — | — | 48/50 (8) |
| `gemini-3.1-flash-live-preview` | — | — | — | — | — |
| `gemini-3.1-pro-preview-customtools` | Checkpoint | 31/31 (0) | 56/56 (22) | 50/50 (9) | 47/50 (8) |
| `gemini-3.5-flash-lite` | — | — | — | — | 47/50 (8) |
| `gemini-3.6-flash` | — | — | — | — | 48/50 (8) |
| `gemini-3.7-flash` | — | — | — | — | 48/50 (8) |
| `gemini-3.8-flash` | — | — | — | — | 48/50 (8) |
| `gemini-4-argon` | — | — | — | — | 38/50 (3) |
| `gemini-4-carbon` | — | — | — | — | — |
| `gemini-4-hydrogen` | — | — | — | — | — |
| `gemini-4-neon` | — | — | — | — | — |
| `gemini-embedding-001` | — | — | — | — | — |
| `gemini-embedding-2` | — | — | — | — | — |
| `gemini-flash-latest` | — | — | — | — | — |
| `gemini-flash-lite-latest` | — | — | — | — | — |
| `gemini-pro-latest` | — | — | — | — | — |
| `gemma-4-26b-a4b-it` | Checkpoint | 31/31 (0) | 56/56 (22) | 50/50 (9) | 48/50 (8) |
| `glm-4-32b-0414-128k` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | — |
| `glm-4.5-flash` | — | — | — | — | — |
| `glm-4.5v` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | 50/50 (18) |
| `glm-4.6v` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | 50/50 (18) |
| `glm-4.6v-flash` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | — |
| `glm-4.7-flash` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | 50/50 (18) |
| `glm-4.7-flashx` | — | — | — | — | — |
| `glm-5-turbo` | — | — | — | — | 50/50 (18) |
| `glm-5.3-flash` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | 50/50 (18) |
| `glm-5.3-flashx` | Checkpoint | 31/31 (1) | 56/56 (31) | 50/50 (18) | 50/50 (18) |
| `glm-5.3-flashx-legal` | — | — | — | — | — |
| `glm-5.4` | — | — | — | — | 50/50 (18) |
| `glm-5v-turbo` | — | — | — | — | 50/50 (18) |
| `gpt-6-astra` | Hosted (application only) | 31/31 (31) | — | — | 50/50 (50) |
| `gpt-6-astra-healthcare` | — | — | — | — | — |
| `gpt-6-luna` | Hosted (application only) | 31/31 (31) | — | — | 50/50 (50) |
| `gpt-6-sol` | Hosted (application only) | 31/31 (31) | — | — | 50/50 (50) |
| `gpt-6.1-sol` | — | — | — | — | 49/49 (49) |
| `gpt-6.1-sol-healthcare` | — | — | — | — | — |
| `gpt-6.1-terra` | — | — | — | — | — |
| `gpt-6.2-astra` | — | — | — | — | — |
| `gpt-6.2-astra-healthcare` | — | — | — | — | — |
| `gpt-6.2-sol` | — | — | — | — | — |
| `gpt-6.2-sol-healthcare` | — | — | — | — | — |
| `gpt-daybreak-blue-latest` | — | — | — | — | — |
| `gpt-daybreak-red-latest` | — | — | — | — | — |
| `grok-4.20-0309-non-reasoning` | — | — | — | — | — |
| `grok-4.20-0309-reasoning` | — | — | — | — | — |
| `grok-4.20-multi-agent-0309` | — | — | — | — | — |
| `grok-4.3` | — | — | — | — | 30/50 (28) |
| `grok-4.5` | — | — | — | — | 26/50 (18) |
| `grok-4.6` | — | — | — | — | 26/50 (18) |
| `grok-4.7` | — | — | — | — | 26/50 (18) |
| `kimi-k2.6` | Checkpoint | 31/31 (7) | 56/56 (31) | 50/50 (23) | 50/50 (23) |
| `kimi-k2.7-code` | Checkpoint | 31/31 (7) | 56/56 (31) | 50/50 (23) | 50/50 (23) |
| `kimi-k2.7-code-highspeed` | Checkpoint | 31/31 (7) | 56/56 (31) | 50/50 (23) | — |
| `kimi-k3` | Checkpoint | 31/31 (7) | 56/56 (31) | 50/50 (23) | 50/50 (23) |
| `kimi-k3.1-pro` | Checkpoint | 31/31 (7) | 56/56 (31) | 50/50 (23) | — |
| `kimi-k3.1-pro-highspeed` | Checkpoint | 31/31 (7) | 56/56 (31) | 50/50 (23) | — |
| `magistral-medium-latest` | — | — | — | — | — |
| `meta.llama3-1-70b-instruct-v1:0` | Checkpoint | 31/31 (0) | 56/56 (30) | 50/50 (27) | — |
| `meta.llama3-1-8b-instruct-v1:0` | Checkpoint | 31/31 (0) | 56/56 (30) | 50/50 (27) | — |
| `meta.llama3-3-70b-instruct-v1:0` | Checkpoint | 31/31 (0) | 56/56 (30) | 50/50 (27) | — |
| `meta.llama4-maverick-17b-instruct-v1:0` | Checkpoint | 31/31 (4) | 56/56 (31) | 50/50 (28) | — |
| `meta.llama4-scout-17b-instruct-v1:0` | Checkpoint | 31/31 (4) | 56/56 (31) | 50/50 (28) | — |
| `ministral-14b-2512` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | 50/50 (10) |
| `ministral-14b-latest` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `ministral-3b-2512` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | 50/50 (10) |
| `ministral-3b-latest` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `ministral-8b-2512` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | 50/50 (10) |
| `ministral-8b-latest` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `mistral-embed` | — | — | — | — | — |
| `mistral-large-2512` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | 50/50 (10) |
| `mistral-large-4` | Checkpoint | 31/31 (0) | 56/56 (25) | 50/50 (31) | — |
| `mistral-large-latest` | Checkpoint | 31/31 (0) | 56/56 (25) | 50/50 (31) | — |
| `mistral-medium-2604` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `mistral-medium-latest` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `mistral-small-2603` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | 50/50 (10) |
| `mistral-small-latest` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `north-mini-code-1-0` | Provider SDK | 31/31 (0) | 56/56 (30) | 50/50 (22) | — |
| `north-mini-code-1.0` | Provider SDK | 31/31 (0) | 56/56 (30) | 50/50 (22) | — |
| `north-small-translate-09-2026` | Provider SDK | 31/31 (0) | 56/56 (30) | 50/50 (22) | — |
| `north-small-translate-1.0` | Provider SDK | 31/31 (0) | 56/56 (30) | 50/50 (22) | — |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `nvidia/nemotron-3-ultra-550b-a55b` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | 50/50 (10) |
| `nvidia/nemotron-3.5-bolt-e4b` | Checkpoint | 31/31 (0) | 56/56 (22) | 50/50 (9) | — |
| `nvidia/nemotron-3.5-content-safety` | Checkpoint | 31/31 (0) | 56/56 (22) | 50/50 (9) | 28/50 (8) |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `qwen-flash` | — | — | — | — | — |
| `qwen-flash-character` | — | — | — | — | — |
| `qwen-max` | Provider SDK | 31/31 (1) | 56/56 (24) | 50/50 (13) | — |
| `qwen-mt-flash` | — | — | — | — | — |
| `qwen-mt-lite` | — | — | — | — | — |
| `qwen-mt-plus` | — | — | — | — | — |
| `qwen-plus` | — | — | — | — | 50/50 (13) |
| `qwen-plus-character` | — | — | — | — | — |
| `qwen-plus-character-ja` | — | — | — | — | — |
| `qwen-vl-ocr` | — | — | — | — | — |
| `qwen3-coder-flash` | — | — | — | — | 50/50 (13) |
| `qwen3-omni-flash` | Checkpoint | 31/31 (1) | 56/56 (24) | 50/50 (13) | — |
| `qwen3-vl-30b-a3b` | Checkpoint | 31/31 (1) | 56/56 (24) | 50/50 (13) | — |
| `qwen3-vl-plus` | — | — | — | — | — |
| `qwen3.5-122b-a10b` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | 46/48 (10) |
| `qwen3.5-flash` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | — |
| `qwen3.5-omni-flash` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | — |
| `qwen3.5-omni-plus` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | — |
| `qwen3.5-plus` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | — |
| `qwen3.6-35b-a3b` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | 46/50 (10) |
| `qwen3.6-flash` | — | — | — | — | 48/50 (10) |
| `qwen3.6-plus` | — | — | — | — | 48/50 (10) |
| `qwen3.7-flash` | — | — | — | — | 48/50 (10) |
| `qwen3.7-max` | — | — | — | — | 48/50 (10) |
| `qwen3.7-plus` | — | — | — | — | 48/50 (10) |
| `qwen3.8-flash` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | 48/50 (10) |
| `qwen3.8-max` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | 48/50 (10) |
| `qwen3.8-omni-flash` | — | — | — | — | 45/49 (10) |
| `qwen4-35b-a3b` | Checkpoint | 31/31 (0) | 56/56 (23) | 50/50 (12) | — |
| `qwen4-max` | — | — | — | — | — |
| `sonar` | — | — | — | — | 48/50 (25) |
| `sonar-deep-research` | — | — | — | — | — |
| `sonar-pro` | — | — | — | — | 48/50 (25) |
| `sonar-reasoning-pro` | — | — | — | — | — |
| `tiny-aya-earth` | Provider SDK | 31/31 (0) | 56/56 (27) | 50/50 (21) | — |
| `tiny-aya-fire` | Provider SDK | 31/31 (0) | 56/56 (27) | 50/50 (21) | — |
| `tiny-aya-global` | Provider SDK | 31/31 (0) | 56/56 (27) | 50/50 (21) | — |
| `tiny-aya-water` | Provider SDK | 31/31 (0) | 56/56 (27) | 50/50 (21) | — |
| `voxtral-small-2507` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
| `voxtral-small-latest` | Checkpoint | 31/31 (0) | 56/56 (18) | 50/50 (10) | — |
