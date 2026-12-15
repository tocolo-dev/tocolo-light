# Budgeting multimodal and embedding inputs

Use the [embedding inventory](models.md#embeddings) to choose a model. It lists the raw context window, a separate input budget when known, and each supported media rule. The catalog also includes text-only embeddings.

## Count one embedding item

Use one user message for one embedding. Run a batch as separate items. Tocolo applies only the checkpoint framing described below, rejects tools and conversation history, and reports the full count even when it exceeds a known context window. For text-only embeddings use a single text part. Use `text` to count raw strings without request semantics.

```python
from tocolo import Counter

with Counter("voyage-multimodal-3.5") as model:
    parts = [
        {"type": "text", "text": "Find this product"},
        {"type": "image_dimensions", "width": 560, "height": 100},
    ]
    usage = model.profile_request({"messages": [{"role": "user", "content": parts}]})
    assert usage["breakdown"]["images"] == 100
    assert usage["breakdown"]["framing"] == 0
    print(usage["total"], usage["quality"], usage["context"])
```

Install the [pinned tokenizer](../data/artifacts.json) separately for reproducible raw text counts. With `exact_text` enabled, missing or inferred tokenizers fail. An exact raw tokenizer does not establish how a hosted endpoint wraps a query, formats instructions or resizes media. Include any application-specific prefixes, and leave room for those decisions near a boundary. Use `profile_request` for processed input and `check_context` for raw text counts. Passing a processed total to the raw check can reserve prompt positions twice. Check both `fits` and `input_overflow`. A positive `remaining_context` can coexist with a smaller input cap. An unknown window returns a null fit decision unless a known individual limit already fails.

Check the [embedding inventory](models.md#embeddings) before counting an image or a video. For the four OpenEmbed checkpoints, pass plain text, one image, or one image followed by one text part. `count_request` estimates the [default prompt](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/chat_template.jinja), including the pooling marker. Leave out reserved media placeholders. Use `profile_request` to check the processed total against the 262,144-position window. Raw `check_context` already reserves the pooling position. The [processor study](studies/model-gaps.md#openembed-processor) explains why even text-only counts can differ.

## Embedding processors

| Model | Local convention | Important limit |
| --- | --- | --- |
| [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4/blob/853c867b65b749f3c3c72a06868140d842e04f06/preprocessor_config.json) | A 448 × 448 image contributes 256 merged cells and two markers. The default single-image request uses 267 positions. | One image or one text part per item. Use automatic detail. The default processor targets 3,136 to 602,112 pixels with aspect ratio up to 200∶1. |
| [Nemotron 3.5 Embed 1B and 8B](studies/microsoft-and-nvidia.md#when-dimensions-matter) | Scale the longest side down to at most 1,120 pixels, round down to whole pixels, then pad each side to a multiple of 28. Each grid row adds one marker. | 32,768 positions. One image, text, or both. The bare user template places the image first. Add task-specific retrieval instructions yourself. |
| [OpenEmbed 0.8B, 2B, 4B and 9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/processor_config.json) | One position per 32px merged cell after resizing, plus two vision markers. A 224 × 224 image uses 66 positions alone or 70 in the default request. | Resize targets 65,536 to 8,388,608 pixels. Maximum aspect ratio 200∶1. |
| [Gemini Embedding 2 on Google Cloud](https://docs.cloud.google.com/gemini/platform/models/embeddings/get-multimodal-embeddings) | 258 per image or PDF page with OCR off, 25 per second of audio, 66 per sampled video frame with soundtrack extraction off | 8,192 shared tokens, six images, one PDF up to six pages, 180 seconds combined audio, one video up to 120 frames |
| [Voyage Multimodal 3 and 3.5](https://docs.voyageai.com/reference/multimodal-embeddings-api) | [SDK image counting](https://github.com/voyage-ai/voyageai-python/blob/main/voyageai/_base.py) clamps each image to 50,000–2,000,000 pixels and divides by 560, rounding down. Text segments are joined in order. | 32,000 per item, up to 16 million source pixels per image |
| [Cohere Embed 4](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html) and [Embed 5 Pro and Fast](https://docs.cohere.com/docs/cohere-embed) | Estimate four tokens per 784 pixels, rounding the final count up. Clamp to 3,136–2,458,624 pixels. The [Embed 5 image guide](https://docs.cohere.com/docs/embeddings) gives these bounds for Pro. Both 5 variants use the Embed 4 conversion as an estimate. | Budget 128,000 tokens conservatively. For document images, count rendered pages and any accompanying text. Native PDF parsing is unavailable on these routes. |
| Qwen3-VL-Embedding [2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) and [8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/tree/2c4565515e0f265c6511776e7193b22c0968ddc7) | Default checkpoint image processor, merged 32px grid, 4,096–1,310,720 pixels, two markers. The optional upstream helper overrides the image ceiling to 1,800 cells. | 32,768 context. The [helper](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda/scripts/qwen3_vl_embedding.py) truncates processed inputs at 8,192. The raw budget reserves 20 positions for its default prompt. |
| [Mistral Multimodal Embed 1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/image_transforms.py) | Resize the long side to 448, round to pixels, then round up each side to a multiple of 28. `image` returns merged `encoder_positions`. | The two encoders are independent. Count text and images separately. There is no combined token budget here. |

For Qwen3-VL embeddings, `count_request` estimates the [default template](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/blob/2c4565515e0f265c6511776e7193b22c0968ddc7/chat_template.jinja) with the system instruction, assistant prompt and final pooling marker. Supply up to one video, one image and one text part, in that order. Omit the processor placeholders `<|image_pad|>` and `<|video_pad|>`. With the pinned tokenizer, `x` occupies one raw token and 21 processed positions. Leading whitespace can merge with the role separator. Use `profile_request` to check the processed total at 8,192 without reserving the prompt twice. Custom instructions, media resizing and video timestamps can change the result.

For Gemini, the `gemini_request` adapter accepts singular `content` with text or supported inline image and audio data. Use canonical parts for local PDF bytes and video metadata. Cloud defaults differ from other endpoints and task options. A two-minute silent clip at one FPS uses an estimated 7,920 tokens. At two FPS the same clip exceeds the frame limit. Audio extraction with synchronized timestamps is outside this estimate. The provider can charge additional timestamps when extracting the soundtrack.

Voyage 3.5 video uses the [SDK 0.6.1 calculation](https://github.com/voyage-ai/voyageai-python/blob/460b08164694d4131eac7044c1f4758a8a54472b/voyageai/video_utils.py#L262-L290) with [model-specific constants](https://huggingface.co/voyageai/voyage-multimodal-3.5/blob/e33df0507cb152ea6fc576e5d96d9c51443e4191/client_config.json). Pass dimensions and FPS **after client preprocessing**. The processor keeps whole frame pairs and discards an unmatched last frame. A clip needs at least one complete pair. Multiply clamped pixels per frame by the retained frame count, then divide by 1,120 once. The default one FPS is a planning assumption. Voyage 3 rejects video. File size, batch size, MIME acceptance and upload validity require separate application checks.

### Jina Embeddings v4

For `jinaai/jina-embeddings-v4`, call `image` for the visual positions alone. The checkpoint uses 14-pixel patches merged in groups of 2 × 2. For one image, `count_request` adds nine tokens for the [user header, instruction and closing markers](https://huggingface.co/jinaai/jina-embeddings-v4/blob/853c867b65b749f3c3c72a06868140d842e04f06/modeling_jina_embeddings_v4.py#L203-L227). For a text item, supply the prefix your application uses, such as `Query: ` or `Passage: `. Grouped pages have a different template. Mixed inputs, multiple images in one item, custom pixel limits and video are outside this profile.

We checked 32 sizes against Transformers 5.23.0 `Qwen2VLImageProcessor` using the pinned configuration. All 30 accepted grids and both aspect ratio rejections matched. Expanding each accepted grid in the single-image template and encoding it with the checkpoint tokenizer reproduced all 30 request totals. This checks local inputs before batch padding.

### Visual retrieval queries

The [VultronRetrieverPrime v2](https://huggingface.co/vultr/VultronRetrieverPrime-Qwen3.5-8B-v2/blob/0dbad6137ccfcd9f34bb6999671aef6d9335070a/tokenizer_config.json) and [ColQwen3.5 v4](https://huggingface.co/athrael-soju/ColQwen3.5-4.5B-v4/blob/39aef25e3d7306f3722283b9ae93dccdcdb6aaee/tokenizer_config.json) checkpoints configure a split rule that keeps combining marks with letters. Open the checkpoint by ID to use this rule (`tokenizer.json+split`). Loading the tokenizer file alone as a custom tokenizer uses the split stored in that file.

For example, `नमस्ते दुनिया` costs six raw tokens with the configured split and ten with the standalone file. The [Sentence Transformers query template](https://huggingface.co/vultr/VultronRetrieverPrime-Qwen3.5-8B-v2/blob/0dbad6137ccfcd9f34bb6999671aef6d9335070a/additional_chat_templates/sentence_transformers.jinja) appends ten `<|endoftext|>` markers, giving sixteen positions. Reserve these ten positions once per query. Both profiles cover raw text only. The model configuration allows 262,144 positions and a deployment can impose a lower limit.

### Short text windows

Count the query instruction, separator and text together because tokens can cross their boundaries. For the single-sequence checkpoints below, `text` returns the raw count. Pass it to `check_context`. The raw input limit already reserves the automatic markers.

`count_request` includes the markers in `breakdown.framing`. Tocolo reads the reviewed `embedding_special_tokens` value for the specific [checkpoint](../data/artifacts.json). For example, an input of 254 raw tokens fills all 256 positions on MiniLM L6. For a complete request, use the context result from `profile_request` or compare the processed total with `request_limits()` in Rust. Feeding the processed count back into the raw limit would charge the markers twice. The request remains an estimate because a host may customize its processor.

For a retrieval index, split each source document at the raw input limit and check the final text sent for each chunk. This example assumes the pinned BGE tokenizer is installed in `./tokenizers`. Pass that directory to Python explicitly. Reuse the counter across documents.

```python
from tocolo import Counter, model_info

checkpoint = "BAAI/bge-large-en-v1.5"
raw_limit = model_info(checkpoint)["limits"]["max_input_tokens"]
document = " ".join(["hello"] * 600)

with Counter(checkpoint, cache="./tokenizers", exact_text=True) as model:
    for chunk in model.chunks(document, raw_limit):
        content = [{"type": "text", "text": chunk}]
        item = {"messages": [{"role": "user", "content": content}]}
        profile = model.profile_request(item)
        if profile["context"]["fits"] is not True:
            raise ValueError("Cannot confirm that this chunk fits")
        print(profile["breakdown"]["text"], profile["total"])
```

The two rows show 510 and 90 raw tokens, or 512 and 92 positions after adding `[CLS]` and `[SEP]` to each item. If your application adds a title or prefix to every chunk, include it in the final text and leave space for it when splitting.

| Checkpoint | Sequence length | Raw input limit | Reserved positions |
| --- | ---: | ---: | ---: |
| [Kanana 2 embeddings, 1.3B and 3B](studies/korean-tokenizers.md#embedding-limits) | 4,096 | 4,095 | 1 |
| [MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/sentence_bert_config.json) | 256 | 254 | 2 |
| [MiniLM L12](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/blob/a50ef00143b4d5391434df20ae11632588ac25be/sentence_bert_config.json) | 128 | 126 | 2 |
| [Paraphrase MiniLM L6 v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2/blob/c9a2bfebc254878aee8c3aca9e6844d5bbb102d1/sentence_bert_config.json) | 128 | 126 | 2 |
| [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/main/sentence_bert_config.json) | 384 | 382 | 2 |
| [Multi-QA MPNet](https://huggingface.co/sentence-transformers/multi-qa-mpnet-base-dot-v1/tree/17997f24dca0df1a4fed68894fb0e1e133e60482) | 512 | 510 | 2 |
| Cohere Embed v3 [English](https://huggingface.co/CohereLabs/Cohere-embed-english-v3.0/tree/a73b09960122f77a78083ff79084162793ed9c39) and [multilingual](https://huggingface.co/CohereLabs/Cohere-embed-multilingual-v3.0/tree/0909d6e3b0912a0dc72f15cc70cab568495d0df0) | 512 | 510 | 2 |
| BGE English v1.5 and E5 | 512 | 510 | 2 |
| [GTE base](https://huggingface.co/thenlper/gte-base/blob/c078288308d8dee004ab72c6191778064285ec0c/sentence_bert_config.json) and [large](https://huggingface.co/thenlper/gte-large/blob/4bef63f39fcc5e2d6b0aae83089f307af4970164/sentence_bert_config.json) | 512 | 510 | 2 |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3/blob/main/sentence_bert_config.json) | 8,192 | 8,190 | 2 |
| Qwen3 text embeddings [0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3), [4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b) and [8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af) | 32,768 | 32,767 | 1 |

Perplexity Embed v1 [0.6B](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b/tree/2c4d510dd4a732063c31a0f70193e35067b51fd8) and [4B](https://huggingface.co/perplexity-ai/pplx-embed-v1-4b/tree/06456497a00540a582918fe8dcd3a5eabb207772) have a 32,768-position window and a 32,000-token input limit. The difference is a policy limit. Do not add 768 tokens to the count or reuse the v1 rule for contextual embeddings.

Qwen's pinned tokenizer appends `<|endoftext|>`. With truncation at the advertised 32K length, supplying 32,768 raw tokens drops one input token. If your deployment changes the sequence length or disables automatic special tokens, supply its own limits.

For [OpenSearch Neural Embed v1](https://huggingface.co/opensearch-project/opensearch-neural-embed-v1/tree/6bf3d28a4d19a62ef1a396c31ae9b13eccd798ba), the direct checkpoint fits 8,191 raw tokens plus EOS. The [query prompt](https://huggingface.co/opensearch-project/opensearch-neural-embed-v1/blob/6bf3d28a4d19a62ef1a396c31ae9b13eccd798ba/config_sentence_transformers.json) ends at `Query:` without a space. The [OpenSearch plugin](https://docs.opensearch.org/latest/ml-commons-plugin/pretrained-models/) applies its own prompt and truncates at 512.

[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2/blob/f9972ac22e696a105c482202646979e33e4b5a1e/config_sentence_transformers.json) has room for 8,190 raw tokens plus two sequence markers. Include the task prompt in your input. For search, count `task: search result | query: ` with the query and `title: none | text: ` with each untitled document.

For an [image input](https://huggingface.co/google/embeddinggemma-2/blob/f9972ac22e696a105c482202646979e33e4b5a1e/processor_config.json), pass one image part with optional text before or after it. The image part supplies the placeholder. A square uses 256 visual positions and two image markers at default detail. The complete request uses 260 positions plus your text. Other shapes can differ. Use the checkpoint processor directly for grouped images, audio or video.

Perplexity’s [0.6B](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b/blob/7bba8e7cf2075dec747fa8557f41eb90e70361ed/sentence_bert_config.json) and [9B](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-9b/blob/e6f9fd05b69356dec68b9b15443d3e963f3d2c09/sentence_bert_config.json) late-interaction models encode queries and documents separately. Their default limits are 1,024 query tokens and 4,096 document tokens, including the [role prefix](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-9b/blob/e6f9fd05b69356dec68b9b15443d3e963f3d2c09/config_sentence_transformers.json). Pass `"[Q] " + query` or `"[D] " + document` to the raw counter. Keep the final space in each prefix. It makes the prefix a single special token. Tocolo leaves the role-independent limit unset.

The [0.6B](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-0.6b/blob/91073e9a1fa6f797033647ee7acc6ff27aad77fb/config.json) and [9B](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-9b/blob/dab89ff203fc943c4ca16e51c5882ff92790d758/config.json) v2 Context checkpoints allow 262,144 tokens per sequence including the same role prefix. Count one prefixed query or single-chunk document at a time. The literal `<|chunk_sep|>` takes one token here and six on v2 Late. Tocolo counts supplied text only. It does not format nested chunks or apply [hosted limits](https://docs.perplexity.ai/docs/embeddings/contextualized-embeddings).

## Language model media

[Command A Vision](https://docs.cohere.com/v2/docs/image-inputs) accepts `low`, `high` or `auto` detail. Low costs 256 tokens. Auto switches to high when either side exceeds 768 pixels. At high detail, Tocolo fits the longer side within 2,048 pixels and the shorter within 1,536, preserving aspect ratio. Each 512-pixel tile and the additional preview contribute 256 tokens. Cohere’s 10,000 × 20,000 example gives 2,304 tokens. This is an estimate because the API does not specify every resize boundary. The [model card](https://huggingface.co/CohereLabs/command-a-vision-07-2025) caps the total at 3,328. Count each still image separately. Video is unsupported.

See the [Microsoft and NVIDIA examples](studies/microsoft-and-nvidia.md#when-dimensions-matter) for Phi, Fara, Florence, Cosmos, Nemotron Parse and sampled video.

Check the dedicated `video` capability first. Most generation models with only a vision rule estimate independent frames from dimensions and FPS. This does not establish native video support. [Kanana 2 O](#kanana-2-o) rejects video even when frame dimensions are supplied. Embeddings require a dedicated video rule. Tocolo uses caller metadata and does not decode a container, retrieve URLs, sample actual frames, or charge an implicit soundtrack.

- [Gemma 4](https://huggingface.co/docs/transformers/model_doc/gemma4) can enlarge a small image. Its processor rescales to the selected area and pools 16-pixel patches in groups of 3 × 3. A 480 × 480 image at automatic detail contributes 256 grid positions and two markers.
- [Llama 4](https://huggingface.co/docs/transformers/model_doc/llama4) selects a canvas of up to 16 tiles. A 336 × 336 image uses 147 positions including markers. For larger grids, the processor adds a global view and tile separators. The tests use Transformers defaults because the original checkpoint settings were gated. Bedrock transfers are estimates.
- For `o4-mini`, `gpt-5-mini` and `gpt-5-nano`, Tocolo estimates from unscaled 32-pixel patches. The [current guide](https://developers.openai.com/api/docs/guides/images-vision) supplies multipliers of 1.72, 1.20 and 1.50. Only the sizing bounds come from the [archived guide](https://github.com/llms-txt-archive/openai-platform/blob/dd078704dcff95f182f43a43b4bd1c95c8574a30/api/docs/guides/images-vision.md#L565-L583), whose older GPT-5 multipliers differ. Automatic and high detail allow up to 1,536 patches and 2,048 pixels per side. Low detail allows up to 512 pixels per side. Larger inputs and original detail return an unsupported-input error.
- [DashScope](https://help.aliyun.com/zh/model-studio/vision) uses a different default image budget from the Qwen checkpoints. For the reviewed Qwen 3.5–3.8 paths, automatic detail uses up to 2,621,440 pixels. High detail models the 16,777,216-pixel option. Qwen4-Max defaults to high detail and a 65,536-pixel floor. Video defaults to two FPS, 4–8,000 frames, one spatial grid per pair and a shared clip budget. The implementation follows the guide's general worked example. Model-specific overrides and source-frame availability can differ.
- [MiniMax M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/tree/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe) and [M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041) share an image processor. The 28px merged grid uses a 672² area cap for stills. Video uses pairs, 4–768 sampled frames and up to 768 cells per spatial grid. For video files, the [Qwen3-VL embedding helper](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/blob/2c4565515e0f265c6511776e7193b22c0968ddc7/scripts/qwen3_vl_embedding.py) defaults to one FPS and at most 64 frames. Assuming enough source frames, [qwen-vl-utils](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py) samples at least four, rounds down to complete pairs, and targets 128–768 cells per 32px grid. Lists of preselected frames can use different limits. These estimates omit text timestamps.
- [NVIDIA Nano Omni](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/tree/e5e9932441de940c9a62185c870ea5bcd4cd24e2) uses a dynamic patch grid before pixel shuffle. Video targets 1,024 unmerged patches per frame pair with separate marker tokens. Its centered 16 kHz Parakeet audio frontend gives an estimate of the placeholder count. Timestamp labels and outer prompt framing are excluded.
- [MiMo V2.6](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/tree/c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8) uses 32px cells and 24 kHz audio patches. [GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V/tree/4e2d47eb0b41c5280d8294b17cef9e94fdcfff46) first [upscales the shorter side to at least 28 pixels](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/glm46v/image_processing_glm46v.py#L57-L60) and duplicates stills before temporal merging. [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/processor_config.json) sets 16–8,000 image cells. Related hosted routes are estimates.
- [OpenAI image rules](https://developers.openai.com/api/docs/guides/images-vision) on newly mapped Pro, Codex and GPT-6 variants transfer a related published grid. For document inputs, the page layout and the API also matter. See [Astra video reads](application.md#gpt-63-astra-video-reads).

### OpenAI documents

Tocolo preserves literal spaces in selectable text and uses positioning to infer gaps and line breaks. It reads inline `ActualText` replacements and embedded Unicode maps. For Identity-H and Identity-V fonts without a usable map it can recover characters from [Adobe’s PDF mapping resources](https://github.com/adobe-type-tools/mapping-resources-pdf/tree/2dd5e53fb74a01718b9dfd448a0d1cce6fff2aa5/pdf2unicode) for CNS1, GB1, Japan1, KR and Korea1. Unrecognized identity collections trigger `scanned_warning` when used. Readable parts still count. Columns, rotation and letter spacing can change the extracted text.

Pass the original `input_file` through the Responses adapter to preserve [PDF detail](https://developers.openai.com/api/docs/guides/file-inputs#pdf-detail-levels). Use `low`, `high` or `auto` (the default). The adapter applies each file's setting in user messages and function results. On [measured profiles](studies/direct-preflights.md#openai-responses-pdfs) it estimates selectable text, page framing and scans separately. The adapter recognizes a page-sized scan without decompressing the bitmap. On measured patch-based models it can also estimate a [smaller figure and its caption](studies/direct-preflights.md#figures-on-a-page). The distance between the image and text can affect the charge.

Standalone counts, Chat, unmeasured profiles and uncertain layouts use a fallback of 1,105 visual tokens per page plus local text. A complex page can fall back without changing the estimate for a neighboring scan. Check the warnings. Neither path performs OCR. [Recorded examples](studies/openai-requests.md#pdf-uncertainty) show how far Chat and Responses can differ on the same attachment.

### Qwen checkpoint images

For one user turn with text and still images, the pinned Qwen3.5, Qwen3.8 and Qwen SEA-LION ChatML checkpoints with a 32-pixel grid keep each image between its two vision markers. The [renderer](../src/request/templates.rs) counts one placeholder per image, then substitutes the visual count including both markers. This preserves text boundaries without constructing thousands of image pads. Leading and trailing whitespace is trimmed on the whole turn.

In [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), a 256 × 256 image uses 66 tokens. The complete default user prompt uses 78, or 79 with the digit `7` after the image. Eight repetitions of the image and `1. What does this photo show?` use 604. [Cached tests](../tests/requests.rs) exercise five distinct template versions. The local check used Transformers 5.23.0 with the pinned Jinja templates and fully expanded 32-pixel grids on 267 inputs per checkpoint. All 3,204 totals across 12 identifiers agreed. Several checkpoints share the same assets. Keep these counts as estimates for applications. Hosted aliases, video, tool history and system instructions use other paths.

### Gemini images, documents and clips

Use [the Gemini request adapter](studies/gemini-media.md#build-a-request) for per-part resolution, media inside a function result or a timed clip. A 1,280 × 800 image on `gemini-4-argon` uses an estimated 522 visual tokens at medium resolution. PDF estimates depend on page geometry. Explicit resolution also includes local text extraction. For video, supply a clip end time and budget any audio separately. Use `video` with known frame dimensions for a tighter visual estimate. For audio, the tiled and resolution processors accept uncompressed AIFF and single-stream Ogg Vorbis alongside WAV, FLAC, Ogg Opus and MP3. Pass independently measured sample counts for AAC and M4A. Older Gemini and embedding models have separate rules.

### Claude images and documents

Use `image(width, height)` to count visual patches. Claude selects the [resolution tier](https://platform.claude.com/docs/en/build-with-claude/vision) automatically. The native Messages adapter accepts inline PNG, JPEG, GIF and WebP images and checks a declared MIME type against the header. It does not fetch URLs or validate every pixel.

For complete prompts use [the Messages adapter](studies/claude-messages.md#images-and-pdfs). Tocolo budgets up to 1,568 visual tokens per page using its visible aspect ratio, then adds locally extracted text. A scan, blank page or missing font mapping can trigger `scanned_warning`. Tocolo does no OCR. Check whether [citation overhead](studies/direct-preflights.md#claude-documents) was estimated or omitted.

### Kanana 2 O

For `kakaocorp/kanana-2-o-1.3b`, use one user message with text, still images or mono audio. The estimates follow the [pinned processor settings](https://huggingface.co/kakaocorp/kanana-2-o-1.3b/blob/5112669c1f031c13c2e648c23fdaaa6e33ad88e3/preprocessor_config.json). Video is unsupported.

- Images use automatic resolution, a 32-pixel grid with ties rounded to even and resize thresholds of 102,400 and 1,638,400 pixels. Aspect ratios above 200∶1 are rejected. A 320 × 320 image contributes 100 positions and two delimiters.
- Audio uses 400 to 28,800,000 mono samples at 16 kHz. Count full 160-sample hops, round groups of eight hops up and include two delimiters. One second contributes 15 positions. Resampling requires explicit opt-in.
- Tocolo expands the placeholders in content order and trims the outside of the assembled turn. Keep literal media control strings out of user text. Use raw text mode to measure those strings in isolation.

## Maintaining coverage

Run `python3 scripts/build_catalog.py snapshot.json --metadata-review target/catalog/review.json` for an offline [catalog review](../verification/README.md#reviewing-model-changes). This leaves the registry and prices unchanged. The `media_gaps` queue compares **exact provider and model IDs** with declared input modalities. A video frame fallback is listed separately. Output-only audio never satisfies an input requirement. Review each gap against public documentation or a pinned processor before changing the registry. Platform-side OCR and routed endpoints can differ from direct model behavior.

Add golden dimensions and provenance to [the processor registry](../data/vision_processors.json), exercise boundary failures in [Rust](../tests/media.rs), and add representative [shared contracts](../tests/fixtures/contracts/operations.json). Use [the release checks](../verification/README.md) to compare independent raw tokenizers and verify each language binding. A shared test identifies disagreement between implementations. Only independent evidence can establish agreement with a provider.
