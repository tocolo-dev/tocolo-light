# Lexcount

Lexcount is an MIT-licensed Rust library for counting raw text tokens and counting model-specific audio, image and PDF content locally. Create a counter once and call it inside your application. Python, Node.js, and TypeScript packages use the same compiled Rust library. There is also a CLI.

Building from source requires Rust, CMake and a C++ compiler for the bundled Google SentencePiece runtime. The native Python and Node packages include the compiled runtime.

## Use it from Rust

Add a path dependency in the consuming application's Cargo.toml, adjusting the path to your checkout.

```toml
[dependencies]
lexcount = { path = "../lexcount" }
```

```rust
use lexcount::{Counter, Detail, Options, Quality};

fn main() -> Result<(), lexcount::Error> {
    let model = Counter::new("gpt-4o", Options::default())?;
    let count = model.text("hello world")?;
    assert_eq!((count.tokens, count.quality), (2, Quality::Exact));
    assert_eq!(model.image(1024, 1024, Detail::High)?.tokens, 765);
    Ok(())
}
```

## Coverage in 1.33.0

The December 6, 2026 catalog contains **424 identifiers**. These include provider aliases, snapshots, and open-weight repositories. Of the entries with known release dates, 123 fall between June 5 and December 5, 2026. The catalog covers generation, reasoning, embeddings, reranking, transcription, translation and speech synthesis. Each entry reports its text backend and supported media calculations. [Browse all 424 IDs by provider and counting method](docs/models.md) · [Machine-readable catalog](data/models.json)

| Raw text backend | IDs | Behavior |
| --- | ---: | --- |
| Bundled OpenAI encoding | 39 | Exact ordinary-text counts for the published encoding, including GPT-5.x, GPT-4o, o-series, OpenAI embeddings and the original Inkling Tinker profiles |
| Pinned model tokenizer | 159 | Exact raw counts for the installed artifact, including Cohere embedding, reranking and transcription tokenizers |
| Reconstructed Claude tokenizer | 20 | Bundled model-specific estimates derived from measured vocabularies and boundary rules |
| Published reference or corresponding checkpoint | 90 | Estimates using the pinned local reference, including 19 Gemini SDK mappings, the DashScope Qwen Max reference, Kimi, Qwen, MiniMax, GLM, Mistral and Nemotron |
| Inferred tokenizer or documented base configuration | 57 | Forty-four select family artifacts, including the Gemini 3 Pro reference for Gemini 3.1 Flash Live and TTS. Seven GPT IDs have direct measurements, four healthcare configurations inherit those estimates and two deprecated Daybreak aliases use the encoding of their documented base models |
| Partial reconstruction or measured proxy | 29 | Muse Spark Open, Muse Wonder and Muse Ember use Llama 4 Maverick. Step 5 uses the Step 5 Preview tokenizer. Sonar Reasoning Pro uses a measured Llama 3.3 estimate. Sonar Deep Research uses DeepSeek-R1. Grok 4.3 and two Grok 4.20 chat routes use Grok 2 merge ranks for ASCII words. Grok 4.5–4.7 apply measured rules for emoji, box drawing and mathematical alphanumerics to o200k_base. Gemini 4 Argon, Carbon and Hydrogen use a vocabulary reconstructed from public token usage. Gemini 4 Neon uses Gemma 2. First-generation Nova models count each ASCII digit separately. Nova 2 Lite uses a measured Cohere Command A+ estimate. Mistral Embed uses Mistral’s v1 SentencePiece vocabulary. Three Qwen routes and two Gemini Flash aliases use partial family mappings. Additional recordings support partial mappings for Magistral Medium, GLM-4.5-Flash and Qwen3-VL-Plus |
| General proxy | 30 | Thirty speech and audio API IDs use the generic raw-text estimate. [46 candidate tokenizers compared for Grok and Sonar](docs/remaining-candidates.md#screening-the-installed-tokenizer-catalog) |

Grok 4.20 Multi-Agent inherits the single-agent estimate for visible text. All 152 original generic IDs now have a model-specific method when their assets are installed. Public evidence varies by model. [Model-by-model scores on 137 common prompts](docs/cohort-accuracy.md) · [Grok deployment modes and limits](docs/remaining-candidates.md#grok-420-deployment-modes) · [Original 314 identifiers in 1.1.0](docs/model-ids-1.1.0.txt)

MiMo V2.6 Flash and Pro support exact raw text counts for the two RL checkpoints and measured estimates for three hosted routes. The checkpoints also support local audio patch counts. [MiMo text and audio measurements](docs/speech-and-frontier.md#xiaomi-mimo-v26) · [Ten-model comparison on the same 20 held-out tasks](docs/openrouter-task-study.md)

For Thinking Machines, use `thinkingmachines/Inkling-2-Small` with Hugging Face checkpoints. Use the Lexcount ID `tinker/thinkingmachines/Inkling-2-Small` for the Tinker SDK's ordinary-text counting rules. The same choice exists for Inkling, Inkling-Small and Inkling-2-Mini. [Tokenizer comparisons and provisioning](docs/inkling.md)

Gemini 4 Argon, Carbon and Hydrogen also support estimates for a single text-only Vertex user message. [Accuracy by route, including Neon](docs/gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary)

A replay of 33 OpenRouter routes compares the change in input tokens when switching between the same prose, code and mixed-text samples. [Shared request results](docs/proxy-coverage.md#shared-openrouter-requests)

Eight additional ordinary-text SDK comparisons and ten single-user template replays are available. [Per-model accuracy and remaining differences](docs/prompt-templates.md)

All four Gemini 4 models returned identical input counts for each of 36 prompts on three OpenRouter providers. The local reconstruction overcounted single-user inputs by one to nine tokens on this workload. [Twelve-route comparison](docs/gemini4-and-qwen.md#the-same-prompts-on-twelve-gemini-routes)

A missing external tokenizer also uses a labeled proxy by default. Set `Options { exact_text: true, ..Default::default() }` to require an exact raw-text backend. Unknown identifiers and corrupt installed artifacts produce errors. Special tokens added by request templates, embedding prefixes, paired reranker formatting, prior turns, tool schemas and hidden reasoning require the caller's serialization or provider accounting. The number describes the supplied content.

Of the original 152 generic IDs, 151 now have model-specific methods with tokenizer assets installed. [Sonar Reasoning Pro recordings](docs/sonar-history.md) All 152 IDs were evaluated on 137 shared prompts across three suites. The 50-prompt diagnostic suite includes archived hosted measurements for 59 IDs and SDK or checkpoint comparisons for 77 IDs. Together they cover 111 distinct IDs. The evaluation gives per-model counts, the previous baseline, and separate comparisons against archived provider usage. [Nova 2 Lite input and reply measurements](docs/nova2-recordings.md) · [Gemini Live and Sonar](docs/live-and-sonar.md) · [Grok word boundaries](docs/grok-words-and-remaining-models.md) · [Evidence for the previous 16 changes](docs/specialist-validation.md) · [Common-prompt results and limits](docs/proxy-coverage.md) · [Diagnostic and embedding results](docs/diagnostic-validation.md) · [Hosted tokenizer comparisons](docs/hosted-validation.md) · [Gemini 4 and Qwen Max comparisons](docs/gemini4-and-qwen.md) · [Recent GPT, MiniMax and Gemini measurements](docs/frontier-validation.md) · [Qwen Character, Qwen Flash and Gemini alias measurements](docs/qwen-character-and-gemini-aliases.md) · [Claude and Gemini reconstruction](docs/reconstruction.md)

**71 IDs** have documented image formulas. Twelve Kimi IDs count visual positions using Moonshot’s checkpoint-specific patch budgets. Twenty-one Mistral IDs count rescaled image patches and row markers. GPT models use model-specific tile or patch rules and detail levels. Claude uses the applicable 28-pixel patch tier. **24 IDs** support native PDFs. Claude combines local text extraction with a visual allowance of 1,568 tokens per page. Gemini 2.5 uses 258 tokens per page for default native PDF processing. Gemini Embedding 2 counts 258 tokens per image or PDF page with OCR off and estimates 25 audio tokens per second. [Embedding request replays](docs/speech-and-frontier.md#gemini-embedding-2) Unsupported model/modality combinations return an error. [Accounting rules and sources](docs/architecture.md)

## Count one user message

Ninety-seven identifiers support a complete single-user request, including eighteen Claude identifiers. Twenty-four Mistral identifiers support the default request from mistral-common. The OpenRouter identifier `mistralai/mistral-large-4-0` uses the measured Mistral provider frame. [Mistral checkpoint and hosted measurements](docs/mistral-processors.md) The Claude counter matched 38/38 public gateway receipts and 217/217 common-prompt measurements. [Claude results by model](docs/claude-messages.md) DeepSeek V4.1 Flash and GLM‑5.3 Flash count the exact default checkpoint prompt and estimate four hosted aliases. [Checkpoint and hosted comparisons](docs/route-framing.md#deepseek-glm-and-gpt) Seven GPT routes use the measured Responses frame. MiniMax M4 uses its measured chat frame. Six Amazon Ergo identifiers use Amazon’s checkpoint template. Sixteen cover Qwen, NVIDIA and Gemini. GLM-5.4 supports the measured Z.ai Coding Plan Responses frame. Six further profiles cover specific OpenRouter configurations, including Bedrock Global for Amazon Ergo. [Seven-route comparison and independent checks](docs/route-framing.md) Kimi supports the four published checkpoint templates plus specific hosted profiles. The Cloudflare K3.1 Pro and OpenRouter Moonshot non-thinking routes have different prompt counts. [Kimi profile selection and examples](docs/kimi-processors.md) Install any required tokenizer once and call the method in-process. [Shared English and Japanese comparisons](docs/reading-validation.md)

```python
from lexcount import Counter

with Counter("qwen3.7-plus", cache="./tokenizers") as model:
    text = "What are the three laws of thermodynamics?"
    assert model.text(text)["tokens"] == 9
    assert model.user_message(text)["tokens"] == 19
```

You can fit an optional calibration to complete single-user counts for a particular model and workload. [Gemini chapter-disjoint results and Python example](docs/reading-validation.md#workload-calibration-for-gemini)

Rust exposes `Counter::user_message`, Node and TypeScript expose `userMessage`, and the CLI accepts `user-message`. Hosted model IDs return estimate quality. The two recorded Qwen 3.8 Max requests each used four fewer tokens than the default checkpoint template. [Supported models and accuracy](docs/user-messages.md)

## Count speech locally

Use the model ID, the number of PCM frames in one clip, its sample rate in Hz and the direction relative to the model. You can also pass a local WAV file. Audio counting requires no tokenizer download.

```python
from lexcount import Counter

with Counter("gpt-realtime-2.1") as model:
    print(model.audio(240_000, 24_000, "input"))   # 100 estimated audio tokens
    print(model.audio(240_000, 24_000, "output"))  # 200 estimated audio tokens

with Counter("Qwen/Qwen3-ASR-1.7B-hf") as model:
    print(model.audio(160_000, 16_000, "input"))   # 130 encoder positions
```

Ming‑3.0‑TTS 0.5B counts 125 acoustic prompt positions for ten seconds of reference audio supplied with its transcript. Both the 0.5B and Tiny checkpoints estimate generated audio positions and have separately installable text tokenizers. [Ming examples and codec comparisons](docs/speech-and-frontier.md#ming-30-tts)

Breeze TTS 2 and Fish Audio S2 Pro count reference-audio or generated codec positions and tokenize synthesis text locally. [Audio units, sample rates and codec verification](docs/speech-and-frontier.md#breeze-tts-2-and-fish-audio-s2-pro)

Qwen Audio 3.1 ASR Flash estimates 125 input audio positions for ten seconds of speech. [Comparison against two published WAV requests](docs/speech-and-frontier.md#qwen-audio-31-asr-flash)

Boson Higgs TTS 3 estimates 250 generated codec frames for ten seconds of speech. Its published tokenizer counts the synthesis text separately. [Higgs decoder checks and model IDs](docs/speech-and-frontier.md#boson-higgs-tts-3)

NVIDIA Nemotron 3.5 Transcribe uses 125 audio positions for a ten-second 16 kHz mono clip. [Checkpoint verification](docs/speech-and-frontier.md#nvidia-nemotron-35-transcribe)

At 10 seconds, Salesforce SOV-Transcribe-1 consumes 375 input audio positions and Gradium Phonon 31M English produces an estimated 125 output latent frames. Both models have separately installable raw-text tokenizers. [Processor and decoder comparisons](docs/speech-and-frontier.md#salesforce-transcription-and-gradium-synthesis)

Muse Spark Open counts 125 audio positions for ten seconds of mono 24 kHz audio. Distil-Whisper Large v3 and v3.5 count 1,500 positions for one padded 30-second window. [Muse Spark Open and Distil-Whisper verification](docs/speech-and-frontier.md#muse-spark-open-and-distil-whisper)

Voxtral TTS 2603 accepts a preset voice in `Counter::speech_request`. Its full input count includes the text, voice positions and request markers. [Preset voice examples](docs/mistral-processors.md#voxtral-speech-synthesis)

Rust exposes `Counter::audio` and `Counter::wav_file`. Node exposes `audio` and `wavFile`. Whisper Large v2, Large v3 and Large v3 Turbo count transcript tokens and the 1,500 encoder positions in one padded window of up to 30 seconds. [Whisper verification](docs/speech-and-frontier.md#whisper-large-v3-and-large-v3-turbo) NVIDIA Parakeet TDT v2 and v3 count transcript tokens and valid audio encoder positions with their checkpoint frontends. [Parakeet examples and measurements](docs/speech-and-frontier.md#nvidia-parakeet-tdt) Meta Muse Voice Transcribe counts an acoustic token for each complete 80 ms chunk. [Muse streaming rules](docs/speech-and-frontier.md#meta-muse-voice-transcribe) Cohere Transcribe counts valid encoder positions and Gemma 4 E2B, E4B and 12B count audio placeholders. [Shared processor comparisons](docs/speech-and-frontier.md#cohere-transcribe-and-gemma-4) Canary-Qwen and StepAudio 3 Gen also have local profiles. [Audio units and verification](docs/speech-and-frontier.md#canary-qwen-whisper-large-v2-and-stepaudio-3-gen) The 92 audio-capable IDs cover 80 input and 42 output profiles across OpenAI, Gemini, Qwen, Fish, Mistral, NVIDIA, Salesforce, Gradium, Meta, Distil-Whisper, Xiaomi, Google Gemma, Cohere, Boson, BreezeBlue, StepFun and inclusionAI. At 10 seconds, Voxtral Small Transcribe 3 estimates 125 audio positions, while the Voxtral Small 2507 processor pads the clip to 375. [Voxtral examples and processor tests](docs/voxtral.md) The Gemini audio-understanding profile targets the Gemini Developer API. Qwen Omni 3.8 uses the default mono processing mode. Each result identifies the counting method. [Audio directions by model](docs/models.md#audio) · [Qwen rates, Gemini measurements and a cross-provider text comparison](docs/multimodal-recordings.md) · [Speech rules, Amazon Ergo and Artificial Analysis coverage](docs/speech-and-frontier.md)

## Provision an open tokenizer

From the repository root, run the installer once on a connected machine, or supply a local file. The cache can then be copied into an offline deployment. The script uses the upstream revision and verifies SHA-256 before atomic installation. Gated artifacts can be installed with `--file /path/to/authorized/tokenizer.json`. Review the linked model card for terms. [Artifact manifest](data/artifacts.json)

```sh
python3 scripts/fetch_tokenizer.py Qwen/Qwen3-8B --cache ./tokenizers
cargo run --release --locked -- --cache ./tokenizers --exact-text text Qwen/Qwen3-8B "你好，世界"
```

Pass the same directory as `Options::cache` in Rust or `cache` in Python and Node. Each counter loads its selected tokenizer once. Multiple model IDs that share identical tokenizer bytes can use the same cached file.

## Python and Node packages

Run the host packaging command from the repository root with Rust, a C++ toolchain, CMake, Python 3.11+, Node 20+, and npm available. It builds a platform wheel and an npm tarball containing the native library and license notices.

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-1.33.0-*.whl
npm install ./dist/lexcount-native-1.33.0-*.tgz
```

Install the wheel or tarball matching the consuming machine. Deployment from the wheel requires Python 3.10+. The Node package uses Koffi. A source checkout can also load a separately built shared library through the `library` constructor option or `LEXCOUNT_LIBRARY`.

```python
from lexcount import Counter

with Counter("claude-opus-5-5") as model:
    print(model.text("Summarize these results."))
    # {'tokens': ..., 'quality': 'estimate', 'method': 'claude_v5_5'}
    print(model.image(1920, 1080)["tokens"])  # 2691
```

```ts
import { Counter } from "lexcount-native";

const model = new Counter("gpt-4o", { exactText: true });
try {
  console.log(model.text("hello world").tokens); // 2
} finally {
  model.close();
}
```

Both packages run synchronously in-process. Use a worker thread for long counts on a latency-sensitive Node event loop. Other native languages can bind the versioned [C header](bindings/include/lexcount.h).

## CLI and verification

```sh
cargo build --release --locked
printf 'hello world' | ./target/release/lexcount text gpt-4o
./target/release/lexcount dimensions gpt-6-astra 2048 2048 --detail high
./target/release/lexcount image claude-opus-5-5 tests/fixtures/square.png
./target/release/lexcount pdf gemini-2.5-pro tests/fixtures/two-pages.pdf
./target/release/lexcount audio gpt-realtime-2.1 240000 24000 input
./target/release/lexcount wav Qwen/Qwen3-ASR-1.7B-hf tests/fixtures/silence.wav input
./target/release/lexcount models

cargo test --locked
cargo run --release --example throughput
```

CLI successes are JSON on stdout. Errors go to stderr with nonzero exit status. The standard test suite runs offline after dependencies have been fetched. The full parity test additionally needs the pinned artifacts. [Test results, benchmarks, and release checks](docs/verification.md)

## License

Original code is MIT. Third-party software and model artifacts retain their respective terms. The repository distributes pin metadata for external tokenizers. Native archives include notices for their dependencies. [License](LICENSE) · [Notices](NOTICE)
