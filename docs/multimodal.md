# Budgeting multimodal and embedding inputs

Use the [embedding inventory](models.md#embeddings) to choose a model. It lists the raw context window, a separate input budget when known, and each supported media rule. The catalog also includes text-only embeddings.

## Count one embedding item

Use one user message for one embedding. Run a batch as separate items. Lexcount applies only the checkpoint framing described below, rejects tools and conversation history, and reports the full count even when it exceeds a known context window. For text-only embeddings use a single text part. Use `text` to count raw strings without request semantics.

```python
from lexcount import Counter

with Counter("voyage-multimodal-3.5") as model:
    parts = [
        {"type": "text", "text": "Find this product"},
        {"type": "image_dimensions", "width": 560, "height": 100},
    ]
    usage = model.count_request({"messages": [{"role": "user", "content": parts}]})
    assert usage["breakdown"]["images"] == 100
    assert usage["breakdown"]["framing"] == 0
    print(usage["total"], usage["quality"], model.check_context(usage["total"]))
```

Install the [pinned tokenizer](../data/artifacts.json) separately for reproducible raw text counts. With `exact_text` enabled, missing or inferred tokenizers fail. An exact raw tokenizer does not establish how a hosted endpoint wraps a query, formats instructions or resizes media. Include any application-specific prefixes, and leave room for those decisions near a boundary. Check both `fits` and `input_overflow`. A positive `remaining_context` can coexist with a smaller input cap. An unknown window returns a null fit decision unless a known individual limit already fails.

The [catalog](models.md) includes 44 embedding identifiers. Check each route before counting an image or a video. For the four OpenEmbed checkpoints, pass plain text, one image, or one image followed by one text part. `count_request` estimates the [default prompt](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/chat_template.jinja), including the pooling marker. Leave out reserved media placeholders. Use `profile_request` to check the processed total against the 262,144-position window. Raw `check_context` already reserves the pooling position. The [processor study](studies/model-gaps.md#openembed-processor) explains why even text-only counts can differ.

## Embedding processors

| Model | Local convention | Important limit |
| --- | --- | --- |
| [OpenEmbed 0.8B, 2B, 4B and 9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/processor_config.json) | One position per 32px merged cell after resizing, plus two vision markers. A 224 × 224 image uses 66 positions alone or 70 in the default request. | Resize targets 65,536 to 8,388,608 pixels. Maximum aspect ratio 200∶1. |
| [Gemini Embedding 2 on Google Cloud](https://docs.cloud.google.com/gemini/platform/models/embeddings/get-multimodal-embeddings) | 258 per image or PDF page with OCR off, 25 per second of audio, 66 per sampled video frame with soundtrack extraction off | 8,192 shared tokens, six images, one PDF up to six pages, 180 seconds combined audio, one video up to 120 frames |
| [Voyage Multimodal 3 and 3.5](https://docs.voyageai.com/reference/multimodal-embeddings-api) | [SDK image counting](https://github.com/voyage-ai/voyageai-python/blob/main/voyageai/_base.py) clamps each image to 50,000–2,000,000 pixels and divides by 560, rounding down. Text segments are joined in order. | 32,000 per item, up to 16 million source pixels per image |
| [Cohere Embed 4](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html) and [Embed 5 Pro and Fast](https://docs.cohere.com/docs/cohere-embed) | Estimate four tokens per 784 pixels, rounding the final count up. Clamp to 3,136–2,458,624 pixels. The [Embed 5 image guide](https://docs.cohere.com/docs/embeddings) gives these bounds for Pro. Both 5 variants use the Embed 4 conversion as an estimate. | Budget 128,000 tokens conservatively. For document images, count rendered pages and any accompanying text. Native PDF parsing is unavailable on these routes. |
| Qwen3-VL-Embedding [2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) and [8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/tree/2c4565515e0f265c6511776e7193b22c0968ddc7) | Default checkpoint image processor, merged 32px grid, 4,096–1,310,720 pixels, two markers. The optional upstream helper overrides the image ceiling to 1,800 cells. | 32,768 context. Lexcount defaults to the [helper's 8,192 input cap](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda/scripts/qwen3_vl_embedding.py). Include query instructions separately. |
| [Mistral Multimodal Embed 1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/image_transforms.py) | Resize the long side to 448, round to pixels, then round up each side to a multiple of 28. `image` returns merged `encoder_positions`. | The two encoders are independent. Count text and images separately. There is no combined token budget here. |

For Gemini, the `gemini_request` adapter accepts singular `content` with text or supported inline image and audio data. Use canonical parts for local PDF bytes and video metadata. Cloud defaults differ from other endpoints and task options. A two-minute silent clip at one FPS uses an estimated 7,920 tokens. At two FPS the same clip exceeds the frame limit. Audio extraction with synchronized timestamps is outside this estimate. The provider can charge additional timestamps when extracting the soundtrack.

Voyage 3.5 video uses the [SDK 0.6.1 calculation](https://github.com/voyage-ai/voyageai-python/blob/460b08164694d4131eac7044c1f4758a8a54472b/voyageai/video_utils.py#L262-L290) with [model-specific constants](https://huggingface.co/voyageai/voyage-multimodal-3.5/blob/e33df0507cb152ea6fc576e5d96d9c51443e4191/client_config.json). Pass dimensions and FPS **after client preprocessing**. The processor keeps whole frame pairs and discards an unmatched last frame. A clip needs at least one complete pair. Multiply clamped pixels per frame by the retained frame count, then divide by 1,120 once. The default one FPS is a planning assumption. Voyage 3 rejects video. File size, batch size, MIME acceptance and upload validity require separate application checks.

### Short text windows

The pinned Sentence Transformers configurations set sequence lengths of [256 for MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/sentence_bert_config.json), [384 for MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/main/sentence_bert_config.json), [8,192 for BGE-M3](https://huggingface.co/BAAI/bge-m3/blob/main/sentence_bert_config.json), and 512 for BGE English v1.5 and E5. The separate raw input budget reserves two boundary tokens for these single-sequence processors. [Qwen3 text embeddings](https://huggingface.co/Qwen/Qwen3-Embedding-4B) have a 32K window. If your application changes the processor or special-token policy, supply your own limits.

## Language model media

Check the dedicated `video` capability first. On generation models with only a vision rule, specifying dimensions and FPS requests a sequence of independent images. It cannot prove native video support. Embeddings require a dedicated video rule. Lexcount uses caller metadata and does not decode a container, retrieve URLs, sample actual frames, or charge an implicit soundtrack.

- [DashScope](https://help.aliyun.com/zh/model-studio/vision) uses a different default image budget from the Qwen checkpoints. For the reviewed Qwen 3.5–3.8 paths, automatic detail uses up to 2,621,440 pixels. High detail models the 16,777,216-pixel option. Qwen4-Max defaults to high detail and a 65,536-pixel floor. Video defaults to two FPS, 4–8,000 frames, one spatial grid per pair and a shared clip budget. The implementation follows the guide's general worked example. Model-specific overrides and source-frame availability can differ.
- [MiniMax M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/tree/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe) and [M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041) share an image processor. The 28px merged grid uses a 672² area cap for stills. Video uses pairs, 4–768 sampled frames and up to 768 cells per spatial grid. Qwen3-VL embedding video uses a 32px grid, one FPS and up to 64 frames. These estimates omit text timestamps.
- [NVIDIA Nano Omni](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/tree/e5e9932441de940c9a62185c870ea5bcd4cd24e2) estimates dynamic image patches before pixel shuffle. Video targets 1,024 unmerged patches per frame pair with separate marker tokens. Audio uses the centered 16 kHz Parakeet frontend and counts placeholders. Timestamp labels and outer prompt framing are excluded.
- [MiMo V2.6](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/tree/c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8) uses 32px cells and 24 kHz audio patches. [GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V/tree/4e2d47eb0b41c5280d8294b17cef9e94fdcfff46) first [upscales the shorter side to at least 28 pixels](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/glm46v/image_processing_glm46v.py#L57-L60) and duplicates stills before temporal merging. [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/processor_config.json) sets 16–8,000 image cells. Related hosted routes are estimates.
- [OpenAI image rules](https://developers.openai.com/api/docs/guides/images-vision) on newly mapped Pro, Codex and GPT-6 variants transfer a related published grid. [PDF inputs](https://developers.openai.com/api/docs/guides/pdf-files) use selectable text plus a fixed 1,105-token estimate per page. Neither calculation certifies a provider's rasterization or billing. See [Astra video reads](application.md#gpt-63-astra-video-reads).

## Maintaining coverage

Run `python3 scripts/build_catalog.py snapshot.json --metadata-review target/catalog/review.json` for an offline [catalog review](../verification/README.md#reviewing-model-changes). This leaves the registry and prices unchanged. The `media_gaps` queue compares **exact provider and model IDs** with declared input modalities. A video frame fallback is listed separately. Output-only audio never satisfies an input requirement. Review each gap against public documentation or a pinned processor before changing the registry. Platform-side OCR and routed endpoints can differ from direct model behavior.

Add golden dimensions and provenance to [the processor registry](../data/vision_processors.json), exercise boundary failures in [Rust](../tests/media.rs), and add representative [shared contracts](../tests/fixtures/contracts/operations.json). Use [the release checks](../verification/README.md) to compare independent raw tokenizers and verify each language binding. A shared test identifies disagreement between implementations. Only independent evidence can establish agreement with a provider.
