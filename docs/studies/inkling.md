# Inkling checkpoints and Tinker token counts

Lexcount supports the four released Inkling models. Use the checkpoint ID when counting for Hugging Face. The `tinker/` prefix is a Lexcount selector for the Tinker SDK’s ordinary-text behavior. A request to Tinker itself uses the model name without that prefix. All counts apply to caller-supplied text before rendering a chat. [Thinking Machines SDK mapping](https://github.com/thinking-machines-lab/tinker-cookbook/blob/4fa3ab8949b7f172ce37256bfcd8203f85d88e37/tinker_cookbook/tokenizer_utils.py#L108-L157)

| Checkpoint ID | Tinker counting profile |
| --- | --- |
| `thinkingmachines/Inkling` | `tinker/thinkingmachines/Inkling` |
| `thinkingmachines/Inkling-Small` | `tinker/thinkingmachines/Inkling-Small` |
| `thinkingmachines/Inkling-2-Small` | `tinker/thinkingmachines/Inkling-2-Small` |
| `thinkingmachines/Inkling-2-Mini` | `tinker/thinkingmachines/Inkling-2-Mini` |

The original generation uses o200k ordinary ranks on Tinker. Generation 2 uses H200K. Each pair of checkpoints shares byte-identical Hugging Face tokenizer files within its generation. The first-generation Tinker profiles run with the bundled o200k encoding. For the second generation, the installer retrieves the 3.4 MB published rank file. The native encoder uses the first 199,998 ordinary ranks. Its token boundary selection follows the backtracking algorithm used by the provider SDK. [First-generation checkpoint](https://huggingface.co/thinkingmachines/Inkling/tree/828496eeae4c243ff1a22f7f28ff83694f2f7bc9) · [Inkling 2 Small checkpoint and rank file](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) · [Provider SDK 0.5.0](https://pypi.org/project/tml-renderers/0.5.0/)

For Inkling 2 Small, a space followed by five plus signs counts as **three** tokens using the checkpoint and **two** using Tinker. The literal string `<|endoftext|>` counts as **one** with the checkpoint and **seven** as ordinary SDK input. On 1,568 punctuation runs the two interfaces give different counts on 325 inputs. Using separate profiles preserves both results. [Measurements](../evidence/inkling-parity.json)

Each of the eight profiles matched its corresponding implementation on the 137 shared evaluation prompts, 512 seeded mixed-text inputs and 1,568 punctuation runs. The verifier also checks literal markers, known-answer vectors, long inputs and every ordinary token ID against the SDK's decoded bytes. The H200K rank file also contains 60 control IDs. Three have different names in Tinker. Those controls are outside ordinary text encoding. [Per-family results and count vectors](../evidence/inkling-parity.json)

One local arm64 macOS release build took 57 ms to prepare the H200K counter and count its first prompt. Reusing it took about 2 µs per 73-byte input and processed a repeated 74,752-byte mixed UTF-8 input at 38 MiB/s. The benchmark measures a single thread. [Benchmark source](../../examples/throughput.rs)

## Reproduce locally

For counting, install the assets for the profile you intend to use. The installer checks the pinned hash. The verifier additionally uses PyTorch, `tml-renderers==0.5.0` and Python tokenizers. Set `LEXCOUNT_LIBRARY` to the compiled release library. The first-generation published rank file is needed only for the independent check of every ordinary rank. [Published first-generation rank file](https://huggingface.co/thinkingmachines/Inkling/resolve/828496eeae4c243ff1a22f7f28ff83694f2f7bc9/tiktoken/tokenizer.model)

```sh
for model in thinkingmachines/Inkling thinkingmachines/Inkling-2-Small tinker/thinkingmachines/Inkling-2-Small; do
  python scripts/fetch_tokenizer.py "$model" --cache ./tokenizers
done
python scripts/eval/verify_inkling.py --cache ./tokenizers --diagnostics ./diagnostics --fetch \
  --o200k-ranks ./tokenizer.model --output ./inkling-parity.json
cargo run --release --example throughput -- tinker/thinkingmachines/Inkling-2-Small ./tokenizers
```
