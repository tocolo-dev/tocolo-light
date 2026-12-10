# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · **Français** · [한국어](README.ko.md)

Lexcount est une bibliothèque Rust pure sous licence MIT dédiée au **comptage de tokens hors ligne sensible au modèle, à l'extraction d'intervalles d'octets UTF-8, à la gestion de budget de requêtes, au profilage de prompts et à l'estimation de coûts**. Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go et WebAssembly partagent exactement le même moteur compilé. Le comptage n'effectue **aucun appel réseau** et ne nécessite aucune clé API, CMake, compilateur C++ ni poids de modèle.

Le catalogue (**instantané de décembre 2026** : `models.dev` + révisions amont épinglées par SHA-256) couvre **455 identifiants de modèles** et **185 artefacts de tokeniseurs vérifiés par SHA-256** chez OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI ainsi que des modèles audio et d'embeddings—incluant **155 profils vision, 98 audio, 73 PDF, 120 modèles de chat vérifiés et 247 grilles tarifaires (dont 42 avec paliers de contexte long)**. Chaque comptage indique explicitement `quality` (`exact`, `formula` ou `estimate`) et `method`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Lexcount Dual-Path Architecture" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **Navigation rapide** : [Catalogue des modèles](../models.md) · [Précision et couverture](../coverage.md) · [Guide des fonctionnalités](../application.md) · [Architecture](../architecture.md) · [Pour les agents IA (`llms.txt`)](../../llms.txt) · [Guide contributeurs et agents (`AGENTS.md`)](../../AGENTS.md)

## Fonctionnalités clés

- **Moteurs natifs 100 % Rust pur et contrôle des tokens spéciaux** : Compilation par défaut sans CMake couvrant `o200k_base`/`cl100k_base` intégrés, Hugging Face `tokenizer.json` en Rust pur (ByteLevel BPE, Metaspace BPE, WordPiece et Unigram sur l'ensemble des 160 dépôts épinglés), SentencePiece en Rust pur, BPE classé Tekken/tiktoken, automate DFA Claude reconstruit, Gemini 4, Grok, Kimi, DashScope et Inkling H200K—plus `Counter::from_tokenizer_bytes` pour les tokeniseurs privés et `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` via `text_with_special`.
- **Double voie de débit (exact multi-Go/s + échantillonnage universel à halo 32 o et lecture disque `pread`)** : Le comptage exact passe à l'échelle de façon monotone sur cœurs symétriques et asymétriques (**0,8–6,9 Go/s** sur 16 Mo ; **2,5×–42×** plus rapide en monocœur et **30×–286×** sur 18 cœurs face à Hugging Face `tokenizers` `encode_fast`, et **4×–26×** en lots parallèles de 1 024 documents). Pour les très grands documents et fichiers sur disque, `estimate_sampled` et `estimate_file_sampled` (`pread`/`seek_read` sécurisé sans charger le fichier en RAM) associent échantillonnage stratifié avec halo contextuel de 32 octets et intervalles de confiance à 95 % (`lower_bound_95` / `upper_bound_95`), atteignant **83–337 Go/s** à **0,01 %–0,03 % d'erreur réelle** sur 16 Mo (~32 Ko lus) et **142–311 Go/s** sur des fichiers disque de 512 Mo (~1 Mo de RAM). `check_context_sampled` bascule automatiquement vers le comptage exact uniquement près de la limite de contexte.
- **Requêtes structurées, cache de prompt, profilage et comparaison** : `Request` / `RequestCount` canonique avec ventilation détaillée (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`, `cached_input_tokens`, `warnings`), attribution par section avec `profile_request`, comparaison multi-modèles `compare` et adaptateurs pour **OpenAI Chat Completions & Responses**, **Anthropic Messages** (suivi des points d'arrêt `cache_control`), **Google Gemini `generateContent`** et modèles de chat open-weight.
- **Budget, découpage, rognage, intervalles et streaming** : `text_batch` parallèle, `fits()` court-circuité en O(1), `truncate()` en une passe, intervalles d'octets UTF-8 exacts `token_spans()`, découpage `chunk_with()` avec chevauchement et frontières sémantiques, `trim_request()` préservant les paires d'appels d'outils, `BatchPlanner` plafonné en coût, `ModelLimits::check()` et `StreamCounter` incrémental O(N) pour flux SSE (avec `push_bytes` pour les trames UTF-8 scindées).
- **Analyse de coûts hors ligne personnalisable** : `PriceSheet` en arithmétique entière exacte au billionième de dollar (trillionths USD), grilles personnalisées/fusionnées, remises batch et paliers de contexte long.
- **Entrées multimodales et comptage de dépôts** : En-têtes d'images (octets et fichiers), PDF natifs (alerte PDF scanné), en-têtes audio PCM/WAV/FLAC/OGG-Opus/MP3 (avec rééchantillonnage optionnel), estimation vidéo et comptage parallèle de répertoires respectant `.gitignore` (`lexcount count-dir`, avec `--sampled` et `--exclude`).
- **Résolution intelligente d'alias** : Résout les identifiants exacts, la casse, les préfixes de passerelle/fournisseur (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`) et les instantanés datés (rétrogradés automatiquement en `estimate`).

## Démarrage rapide en Rust

```toml
[dependencies]
lexcount = "2.0" # Depuis un clone local : lexcount = { path = "../lexcount" }
# Fonctionnalités optionnelles : cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# Compilation minimale sans système de fichiers : default-features = false, features = ["bundled-openai", "portable-spm"]
```

```rust
use lexcount::{
    BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
    Usage,
};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);

    // Comptage par lots, vérification de contexte et groupement déterministe
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // Découpage par paragraphe avec chevauchement et comptage incrémental en streaming
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // Estimation de coût hors ligne exacte et personnalisable
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

Utilisez `CounterPool` pour partager les tokeniseurs vérifiés entre modèles et threads, `Counter::from_artifact_bytes` pour les artefacts en mémoire ou `Counter::from_tokenizer_bytes` pour les tokeniseurs privés. L'option `exact_text: true` rejette tout proxy ou repli d'instantané.

## Bindings multilingues

Tous les bindings natifs s'appuient sur la même ABI C versionnée (`lexcount_v2_*`, définie dans [bindings/include/lexcount.h](../../bindings/include/lexcount.h)). Compilez la bibliothèque partagée avec `cargo build --release --locked --features ffi,parallel --lib`.

### Python & Node.js / TypeScript

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "bonjour le monde"])
    spans = model.token_spans("hello world")  # [(0, 5), (5, 11)]
    profile = model.profile_request({
        "system": [{"type": "text", "text": "Soyez bref."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Bonjour"}]}],
    })
    print(counts, spans, profile["total"], profile["sections"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Bonjour le monde"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "bonjour le monde"]);
  console.log(counts, counter.tokenSpans("hello world"));
  console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Bonjour le monde"));
} finally {
  counter.close();
}
```

Python et Node embarquent également des outils de cache hors ligne sans dépendance externe (`lexcount.cache` et `lexcount-native/cache`), des définitions de types complètes ([Python `.pyi`](../../bindings/python/lexcount/__init__.pyi), [TypeScript `.d.ts`](../../bindings/node/index.d.ts)) et le chargement de tokeniseurs locaux.

### C, C++17, Swift, Ruby & Go

| Langage | Point d'entrée | Description |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | ABI C `lexcount_v2_*` directe avec `lexcount_v2_free` |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | Wrapper RAII header-only (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | Paquet SwiftPM (`Counter`, `StreamCounter`, `CounterPool`, `Sendable`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | Wrapper stdlib `Fiddle` zéro dépendance (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | Module cgo autonome avec finaliseurs GC (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # génère dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # génère dist/lexcount-wasm-slim-2.0.0.tgz (sans tables OpenAI intégrées)
```

## CLI et cache hors ligne

```sh
cargo install --path . --locked --features cli,parallel

# Provisionner, vérifier, nettoyer ou empaqueter pour environnements isolés (air-gapped)
lexcount cache install Qwen/Qwen3-8B
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# Inspecter, compter, tronquer, découper, estimer, profiler et comparer
lexcount info gpt-4o
lexcount -q text gpt-4o "bonjour le monde"
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount profile gpt-4o --table < request.json
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Comparer les tokens" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200 --override-model
```

## Performances (Apple Silicon 18 cœurs, `--release --features parallel`)

Reproduisez localement via `cargo run --release --features parallel --example bench_suite` :

| Modèle / Moteur | Latence 82 o | Débit 1 Mo | Débit 16,6 Mo |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (`tokenizer.json` BPE natif) | 0,20 µs | 2,78 Gio/s | **6,09 Go/s** |
| `Llama-3.3-70B` (`tokenizer.json` BPE natif) | 0,19 µs | 2,65 Gio/s | **5,87 Go/s** |
| `gpt-4o` (`o200k_base`, BPE intégré) | 0,21 µs | 3,02 Gio/s | **5,04 Go/s** |
| `DeepSeek-V4.1-Flash` (BPE 3 étapes natif) | 0,26 µs | 2,55 Gio/s | **4,56 Go/s** |
| `bge-large-en-v1.5` (WordPiece natif) | 0,55 µs | 2,34 Gio/s | **3,67 Go/s** |
| `claude-opus-5-5` (DFA reconstruit) | 0,58 µs | 2,50 Gio/s | **3,52 Go/s** |
| `gemma-4-12B-it` (Metaspace BPE natif) | 0,42 µs | 1,81 Gio/s | **2,17 Go/s** |
| `gemini-2.5-pro` (SentencePiece BPE Rust pur) | 0,63 µs | 1,05 Gio/s | **1,38 Go/s** |
| `bge-m3` (Unigram Viterbi natif) | 1,10 µs | 550 Mio/s | **>650 Mo/s** |

### Voie d'échantillonnage haut débit / basse consommation (halo 32 o + `pread`)

| Modèle | Exact (16 Mo) | `estimate_sampled` (16 Mo, 18 c) | Erreur réelle (IC 95 %) | Disque 512 Mo (`pread`) |
| :--- | ---: | ---: | ---: | ---: |
| `gpt-4o` | 4,07 ms (4,02 Go/s) | **0,16 ms (100,6 Go/s)** | **0,01 %** (±0,05 %) | **1,92 ms (279 Go/s)** · ~1 Mo RAM |
| `Qwen/Qwen3.8-27B` | 4,00 ms (4,09 Go/s) | **0,22 ms (74,3 Go/s)** | **0,01 %** (±0,05 %) | **2,37 ms (226 Go/s)** · ~1 Mo RAM |
| `google/gemma-4-12B-it` | 6,58 ms (2,49 Go/s) | **0,12 ms (141,4 Go/s)** | **0,02 %** (±0,05 %) | **3,18 ms (169 Go/s)** · ~1 Mo RAM |
| `claude-opus-5-5` | 4,81 ms (3,41 Go/s) | **0,12 ms (140,7 Go/s)** | **0,01 %** (±0,04 %) | **1,67 ms (321 Go/s)** · ~1 Mo RAM |
| `gemini-2.5-pro` | 10,21 ms (1,60 Go/s) | **0,17 ms (95,3 Go/s)** | **0,02 %** (±0,05 %) | **3,65 ms (147 Go/s)** · ~1 Mo RAM |
| `BAAI/bge-m3` | 35,41 ms (0,46 Go/s) | **0,15 ms (106,7 Go/s)** | **0,03 %** (±0,04 %) | **3,41 ms (157 Go/s)** · ~1 Mo RAM |

[Vérification](../verification.md) · [Architecture](../architecture.md) · [Journal des modifications](../../CHANGELOG.md) · [Contribuer](../../CONTRIBUTING.md) · [Sécurité](../../SECURITY.md) · [Licence](../../LICENSE) · [Mentions](../../NOTICE)
