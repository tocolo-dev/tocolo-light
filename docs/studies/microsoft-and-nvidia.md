# Microsoft and NVIDIA input counts

Start with the [Microsoft](../models.md#microsoft) or [NVIDIA](../models.md#nvidia) inventory. A tokenizer answers how long a string is. An image processor may instead produce positions for a separate encoder. Check the returned `unit`, `quality` and `method` before combining counts or estimating a bill.

## Choosing the text operation

| Input | What to count |
| --- | --- |
| MAI-Thinking-1 | The [technical report, page 6](https://microsoft.ai/pdf/mai-thinking-1.pdf#page=6) identifies `o200k_base`. Tocolo bundles that encoding for ordinary text. Chat framing, generated reasoning and provider-side instructions are separate. |
| Phi, Fara, Nemotron or Cosmos user turn | Choose `user_message` when the [checkpoint appears in the prompt table](../models.md#single-user-prompts). Use `text` on an already rendered prompt. Changing the template, thinking mode or system message can change its length. |
| [DeBERTa](https://huggingface.co/microsoft/deberta-v3-base/tree/8ccc9b6f36199bec6961081d44eb72fb3f7353f3) v2, v3 and multilingual v3 | The default portable backend follows the Transformers 5.23 tokenizer, including its whitespace normalization. For a standard 512-position sequence reserve two markers for one text or three for a pair. Count the two strings separately before adding pair markers. |
| [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b/tree/f9b9dc8d367d443f2479d27aa5d8d2850c0774ee) embeddings | The 0.6B checkpoint reserves one position and the 270M and 27B checkpoints reserve two. Their raw input limits are 32,767 and 32,766. Include any task instructions you supply. |
| NVIDIA text reranking | [Count one query and one document](../application.md#reranking) with `rerank_pair`. Repeat for each candidate. The operation applies the checkpoint's default formatting before truncation. It returns a length and does no scoring. |

For [Nemotron 3 Super](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8/blob/744b1880a37996c5d56bf454ae164dfd74d77c4e/README.md#L271), the catalog uses the default 262,144-position configuration. The extended window requires a different deployment configuration.

## Context windows

- [Nemotron 3.5 Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/blob/45cdd367821cb229f1484dfa665954f738f710dc/config.json) has 65,536 text positions. Its vocabulary contains 262,144 entries. Use the shared 65,536-token window for both E2B and E4B, allowing room for the reply.
- [Bolt E4B 4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/tree/f42033d1f1cbbb6c01610ee05d33644e7a611f49) reuses the E4B BF16 tokenizer for raw text. The GGUF vocabulary and ordered merges match. Compare with llama.cpp using `add_special=false` and `parse_special=true`. The GGUF default inserts a beginning-of-sequence token. Switching off special-token parsing in llama.cpp still recognizes some markers, including `<|tool_call>`. Count the rendered prompt separately if your runtime selects a thinking mode or applies a chat template.
- The [Sigma 3B](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-3B/tree/a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd) and 8B base checkpoints allow 4,096 positions. The Instruct checkpoints allow 8,192 and have a different tokenizer. Both variants count raw text only.
- [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/blob/c889ab03f31f12d73b74227bc56f3d3b22ac1fa6/README.md#L383) accepts a single mono clip of at most one hour at 16 kHz. At that limit audio occupies 45,000 positions in the 65,536-token window.
- The [Super VL checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/README.md#L207) has a shared 1,048,576-position limit. A serving recipe's batch size does not establish a separate output limit. Check the actual deployment when using a gateway.

## When dimensions matter

The same image can have very different counts. At 448 × 448 with automatic detail, Phi-3 Vision allocates 2,509 positions with its 16-crop budget and Phi-3.5 allocates 757 with four crops. [Phi-4 Multimodal](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/tree/93f923e1a7727d1c4f446756212d9d3e8fcc5d81) yields 545. Adding one column gives 561 and adding one row gives 562 because the processor uses row separators. Fara-7B uses a merged 28-pixel grid and yields 258. Fara 1.5 uses 32 pixels and yields 198.

| Checkpoint | What the media count includes |
| --- | --- |
| [Florence-2](https://huggingface.co/microsoft/Florence-2-base/tree/5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac) | 577 visual encoder positions. Keep them separate from the decoder limit. |
| [Nemotron Parse 2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0/tree/4e021c03edc92e715d5d788921a927d0cbb4b4d1) | A fixed 3,329 encoder positions. The decoder has its own 9,000-position window. |
| [Nemotron 3.5 Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse/tree/c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423) | A variable page grid in the 16,384-position window. After the processor's resize, multiply the number of 64-pixel columns by the number of 16-pixel rows and add one. A 1,792 × 1,638 page uses 2,471 positions. |
| [Nemotron 3.5 Embed](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16/tree/ab4d88adee8bd90a9435da5cc3c44088d9e9faa1) and Rerank | The automatic Pixtral grid includes one end marker per row. A 1,920 × 1,080 image uses 943 positions. The embedding request supports one image, text, or both, with the image first. Literal `[IMG]` in text is escaped. Task prefixes such as `query: ` are caller-supplied. The reranker pair helper accepts text only. |
| Nano Omni, Super VL, Smaug-Nemotron 3.5 and Bolt 74B | Sampled video frames are grouped in pairs. The visual span includes boundary markers. Count timestamp labels, prompt text and any supported audio track separately. Nano 12B v2 VL uses 258 per sampled frame instead. |

[Super VL NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/tree/ae1368329b1fc76b71534c5d04b87b35d9cc6e15), [Smaug BF16](https://huggingface.co/abacusai/Smaug-Nemotron-3.5/tree/d245157a075939438fa9433e2ec26a2e677e8e6a) and [Smaug NVFP4](https://huggingface.co/abacusai/Smaug-Nemotron-3.5-NVFP4/tree/68b31ba7b0d9870fda19fc47eda1efecbe772985) share the Super VL BF16 tokenizer and chat template. Their [processor configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/blob/ae1368329b1fc76b71534c5d04b87b35d9cc6e15/processor_config.json) spells out a downsampling factor of two. The [processor](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/blob/ae1368329b1fc76b71534c5d04b87b35d9cc6e15/image_processing_nemotron_h_omni.py) derives the same factor from the ratio of 0.5. The [BF16 configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/processor_config.json) also lists an audio feature extractor. None of these four profiles enables audio counting.

One second of mono audio produces 13 placeholders for Phi-4 Multimodal at 16 kHz and 10 for [VibeVoice ASR](https://huggingface.co/microsoft/VibeVoice-ASR-HF/tree/f22241c2062b3b25272bf117397e03d73381037a) at 24 kHz. VibeVoice includes both delimiters and excludes duration text. NVIDIA ASR checkpoints can report encoder positions, while Audio Flamingo reports placeholders. See the [audio units](../models.md#audio) and [multimodal guide](../multimodal.md).

## Reproduce the processor checks

Build the native library from the repository root. Use a separate Python environment with Transformers 5.23.0, Tokenizers 0.23.3, PyTorch 2.8.0 and torchvision 0.23.0. The first run with `--fetch` obtains pinned static files after you have reviewed the [artifact terms](../../data/artifacts.json). Remove that flag for offline repeats. The checks use no weights or checkpoint Python code.

```sh
cargo build --release --locked --features ffi --lib
export TOCOLO_LIBRARY="$PWD/target/release/libtocolo.dylib"  # Linux uses libtocolo.so
for check in microsoft_media nvidia_media asr_and_audio_spans; do
  python scripts/eval/verify_"$check".py --sources "target/verification/$check" --fetch
done
```

The [Microsoft checks](../../scripts/eval/verify_microsoft_media.py) cover 121 images and 12 audio clips. The [NVIDIA and Smaug checks](../../scripts/eval/verify_nvidia_media.py) cover 256 images and 448 sampled videos. They combine Transformers processors with independent calculations for checkpoints that use custom code. The [speech checks](../../scripts/eval/verify_asr_and_audio_spans.py) cover six checkpoints and 16 clip lengths each. [Reranker fixtures](../../scripts/eval/verify_rerank_pairs.py) have a separate offline replay. These tests establish local processor behavior. A hosted service can change the preprocessing or bill in other units.
