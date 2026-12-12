# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · **Français** · [한국어](README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 463 IDs · 192 Pins](https://img.shields.io/badge/catalog-463%20IDs%20%C2%B7%20192%20pins-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** compte les tokens, vérifie les limites de contexte et estime les coûts sur votre machine. La bibliothèque et la CLI utilisent le même moteur Rust. Le comptage fonctionne sans connexion, clé d’API ni poids du modèle. Certains modèles nécessitent un fichier de tokenisation à installer séparément.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/architecture-light.svg">
    <img alt="Architecture double voie de Lexcount" src="../assets/architecture-light.svg" width="860">
  </picture>
</p>

> **Navigation rapide** : [Catalogue des modèles](../models.md) · [Précision et couverture](../coverage.md) · [Guide des fonctionnalités](../application.md) · [Architecture](../architecture.md) · [Pour les agents IA (`llms.txt`)](../../llms.txt) · [Guide contributeurs et agents (`AGENTS.md`)](../../AGENTS.md)

## Choisir une méthode de comptage

Pour le texte brut, consultez les champs `quality` et `method` de `text()`. Le catalogue comprend des alias et des modèles hébergés qui partagent un même tokenizer. L’option `exact_text: true` refuse les estimations du texte brut. La structure des requêtes et les médias peuvent encore nécessiter une estimation.

`exact` donne le nombre de tokens selon l’encodage local sélectionné. `formula` applique une règle documentée, par exemple le calcul du nombre de blocs d’une image. `estimate` signale une approximation, notamment avec un tokenizer reconstruit ou de substitution. La facturation du fournisseur peut différer même si le comptage du texte brut est exact.

- **Entrée complète.** Utilisez `text()` pour une chaîne ou `count_request()` pour une requête structurée. Avec l’encodage intégré de `gpt-4o`, `hello world` occupe deux tokens avant l’ajout du format de conversation. Lexcount renvoie des nombres de tokens et, si le moteur le permet, des plages d’octets. Pour obtenir les identifiants du vocabulaire, utilisez par exemple `tiktoken` ou `tokenizers` de Hugging Face.
- **Fichiers volumineux.** `estimate_sampled()` et `estimate_file_sampled()` examinent des échantillons du texte. La cible de 1 % par défaut guide l’échantillonnage. L’erreur réelle peut être plus élevée, surtout si un court passage contient beaucoup de tokens. Pour vérifier une limite, utilisez `check_context_sampled()` et consultez `provisional`. Réservez `check_context_sampled_provisional()` ou `count-dir --provisional-budget` aux décisions qui tolèrent un risque statistique.

Le catalogue embarqué (**instantané de décembre 2026** : `models.dev` + révisions amont épinglées par SHA-256) couvre **463 identifiants de modèles** et **192 artefacts de tokeniseurs épinglés** chez OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Voyage, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI ainsi que des checkpoints audio et d'embeddings—incluant **205 profils image, 103 audio, 89 PDF, 120 gabarits (templates) de chat vérifiés et 248 grilles tarifaires (dont 43 avec paliers de contexte long)**.

## Fonctionnalités clés

- La compilation Rust par défaut inclut `o200k_base` et `cl100k_base` et prend en charge les 160 entrées `tokenizer.json` du catalogue sans CMake. Chargez vos propres tokenizers avec `Counter::from_tokenizer_bytes` et choisissez le traitement des marqueurs enregistrés avec `text_with_special`.
- **Requêtes structurées, cache de prompt, profilage et comparaison** : `Request` / `RequestCount` canonique avec ventilation détaillée `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) ainsi que `cached_input_tokens` et `warnings` au niveau racine, attribution de tokens et de coûts par section via `profile_request`, comparaison multi-modèles `lexcount compare` et adaptateurs pour **OpenAI Chat Completions & Responses**, **Anthropic Messages** (suivi des points d'arrêt de préfixe `cache_control`), **Google Gemini `generateContent`** et templates de chat multi-tours open-weight. *(Note : les champs `reasoning_content` renseignés sont inclus dans le comptage des messages.)*
- Utilisez `fits()` et `truncate()` pour limiter le texte brut, `chunk_with()` pour le découper avec chevauchement, `trim_request()` pour raccourcir les conversations et `BatchPlanner` pour former les lots. Un token peut couper un caractère UTF-8. Les positions de `token_spans()` sont exprimées en octets.
- **Analyse de coûts hors ligne personnalisable** : `PriceSheet` en arithmétique entière exacte au billionième de dollar (10⁻¹² USD), prenant en charge les instantanés embarqués, les grilles personnalisées/fusionnées, les remises batch et les paliers de contexte long.
- Pour une image, indiquez ses dimensions ou appelez `image_bytes()`. Selon le modèle, le calcul pour un PDF se fonde sur le nombre de pages ou ajoute un forfait visuel au texte extrait. `scanned_warning` signale que l’extraction n’a donné aucun texte. Lexcount n’effectue pas de reconnaissance optique de caractères.
- Pour l’audio, indiquez le nombre de trames PCM et la fréquence d’échantillonnage ou fournissez des données WAV, FLAC, Ogg Opus ou MP3. `--allow-resample` estime le nombre de trames à la fréquence requise. Vérifiez `unit` avant de comparer les résultats. Les positions de l’encodeur et les trames du codec peuvent différer des tokens facturables.
- Pour la [vidéo](../application.md#choosing-a-video-rule), indiquez la durée en millisecondes et les paramètres d’image requis par le modèle. Lexcount n’ouvre pas de conteneur vidéo. Consultez `capabilities.video` pour savoir si une règle spécifique existe. Une estimation par image ne garantit pas que le modèle accepte directement la vidéo.
- `lexcount count-dir` traite les fichiers en parallèle en respectant `.gitignore`. Utilisez `--sampled` pour les fichiers volumineux.
- **Résolution intelligente d'alias** : Résout les identifiants exacts, les correspondances insensibles à la casse, les préfixes de passerelle/fournisseur (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`) et les instantanés datés (rétrogradant automatiquement en `estimate` en cas de repli d'un instantané daté vers son modèle de base).

## Benchmarks

Mesurés sur Apple M5 Max (18 cœurs), Rust `1.100`, profil release (`--features parallel,hf-tokenizers`), avec des médianes exprimées de façon cohérente en **Go/s décimaux (10⁹ o/s)**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount exact en Rust pur face à Hugging Face tokenizers 0.22" src="../assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/benchmarks-dual-path-light.svg">
    <img alt="Débits de Lexcount sur les entrées complètes et par échantillonnage" src="../assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> Les entrées de 16 Mo répètent du texte et du code. Le test sur 1 Mio de code Rust utilise du texte sans répétition. Les temps sur l’entrée complète incluent les estimations locales, notamment pour Claude. Le débit de l’échantillonnage correspond à la taille totale de l’entrée divisée par le temps écoulé. L’erreur se mesure par rapport au comptage local complet. L’intervalle nominal à 95 % reflète uniquement l’incertitude d’échantillonnage. La comparaison avec Hugging Face utilise `encode_fast(text, false).len()` ou `encode_batch_fast(..., false)` sur des tokenizers équivalents.
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>Détail des mesures et erreurs d’échantillonnage</strong></summary>

### Débit sur l’entrée complète (Go/s décimaux)

| Modèle / Moteur | Latence 82 o | 16 Mo ASCII (1 cœur) | 16 Mo ASCII (18 cœurs) | 16 Mo Unicode mixte (18 cœurs) |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (`tokenizer.json` BPE natif) | 0,20 µs | 0,56 Go/s | **6,91 Go/s** | 4,21 Go/s |
| `Llama-3.3-70B` (`tokenizer.json` BPE natif) | 0,19 µs | 0,52 Go/s | **6,68 Go/s** | 5,16 Go/s |
| `text-embedding-3-small` (`cl100k_base`, BPE intégré) | 0,17 µs | 0,57 Go/s | **6,55 Go/s** | 4,25 Go/s |
| `gpt-4o` (`o200k_base`, BPE intégré) | 0,21 µs | 0,47 Go/s | **5,99 Go/s** | 3,78 Go/s |
| `zai-org/GLM-5.3-Flash` (`tokenizer.json` BPE natif) | 0,21 µs | 0,43 Go/s | **5,57 Go/s** | 4,35 Go/s |
| `mistral-large-2512` (Tekken BPE natif) | 0,24 µs | 0,49 Go/s | **5,56 Go/s** | 3,43 Go/s |
| `DeepSeek-V4.1-Flash` (BPE natif en 3 étapes) | 0,25 µs | 0,39 Go/s | **5,21 Go/s** | 1,78 Go/s |
| `claude-opus-5-5` (DFA reconstruit) | 0,62 µs | 0,47 Go/s | **4,96 Go/s** | 3,29 Go/s |
| `bge-large-en-v1.5` (WordPiece natif) | 0,28 µs | 0,32 Go/s | **3,80 Go/s** | 1,15 Go/s |
| `gemma-4-12B-it` (Metaspace BPE natif) | 0,22 µs | 0,20 Go/s | **2,58 Go/s** | 2,52 Go/s |
| `Amazon-FMR/Ergo` (Metaspace BPE natif) | 0,38 µs | 0,18 Go/s | **2,38 Go/s** | 2,64 Go/s |
| `gemini-2.5-pro` (SentencePiece BPE Rust pur) | 0,60 µs | 0,12 Go/s | **1,55 Go/s** | 1,72 Go/s |
| `bge-m3` (Unigram Viterbi natif) | 0,43 µs | 0,06 Go/s | **0,82 Go/s** | 0,46 Go/s |

### Opérations de planification et de streaming

| Opération | Médiane | Notes |
| :--- | ---: | :--- |
| `text_batch` (1 024 docs, `rayon`) | 0,18–0,25 ms | ~4,0–5,5 M docs/s |
| `fits()` court-circuit O(1) (265 Ko) | <0,001 µs | Évite la tokenisation via les bornes de longueur |
| `truncate()` indice de préfixe en une passe (265 Ko → 128 tok) | 4,88–5,38 µs | Aucun décodage complet du document |
| `chunk_with()` (271 Ko → paragraphes de 512 tok) | 1,01–3,27 ms | Découpeur `token_spans` O(N) en une passe |
| `trim_request()` (120 tours, 12,9 k → 4,3 k tok) | 0,34–0,40 ms | Recherche exacte amorcée par estimation, sûre pour les paires d'outils |
| `StreamCounter` (200 deltas SSE) | 0,08–0,09 ms | Réanalyse incrémentale des frontières |

Les [tableaux en anglais](../../README.md#benchmarks) présentent toutes les mesures de planification et de traitement en continu.

### Échantillonnage stratifié et lecture sur disque

| Modèle | Entrée complète (16 Mo) | `estimate_sampled` (16 Mo RAM, 32 Ko lus) | Erreur réelle (IC 95 %) | Erreur sur corpus réel de dépôt 5,09 Mo | Disque hétérogène 512 Mo (`pread`, ~1 Mo RAM) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4,95 ms (3,30 Go/s) | **0,05 ms (305,5 Go/s)** | **0,01 %** (±0,04 %) | **0,21 %** (±0,63 %) | **1,73 ms (311,1 Go/s)** |
| `gpt-4o` | 4,17 ms (3,92 Go/s) | **0,11 ms (144,8 Go/s)** | **0,01 %** (±0,05 %) | **0,31 %** (±0,70 %) | **1,87 ms (289,2 Go/s)** |
| `Qwen/Qwen3.8-27B` | 3,87 ms (4,23 Go/s) | **0,20 ms (83,5 Go/s)** | **0,01 %** (±0,05 %) | **0,38 %** (±0,81 %) | **2,25 ms (240,1 Go/s)** |
| `google/gemma-4-12B-it` | 5,97 ms (2,74 Go/s) | **0,05 ms (336,9 Go/s)** | **0,02 %** (±0,05 %) | **0,38 %** (±0,79 %) | **3,58 ms (150,8 Go/s)** |
| `gemini-2.5-pro` | 9,47 ms (1,73 Go/s) | **0,12 ms (131,0 Go/s)** | **0,02 %** (±0,05 %) | **0,40 %** (±0,79 %) | **3,80 ms (141,9 Go/s)** |
| `BAAI/bge-m3` | 32,27 ms (0,51 Go/s) | **0,19 ms (85,3 Go/s)** | **0,03 %** (±0,04 %) | **0,47 %** (±0,77 %) | **3,37 ms (160,2 Go/s)** |

</details>

## Démarrage rapide en Rust

```toml
[dependencies]
lexcount = "2.0" # Depuis un clone local : lexcount = { path = "../lexcount" }
# Fonctionnalités optionnelles : cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# Compilation minimale texte seul / sans système de fichiers : default-features = false, features = ["bundled-openai", "portable-spm"]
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

    // Comptage par lots, vérification de contexte et regroupement déterministe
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

Utilisez `CounterPool` pour partager les tokeniseurs vérifiés chargés entre modèles et threads, `Counter::from_artifact_bytes` pour les artefacts épinglés en mémoire ou `Counter::from_tokenizer_bytes` pour les tokeniseurs privés/non répertoriés. L'option `exact_text: true` rejette tout proxy ou repli d'un instantané daté vers son modèle de base.

## Bindings multilingues

Tous les bindings natifs s'appuient sur la même ABI C versionnée (`lexcount_v2_*`, définie dans [bindings/include/lexcount.h](../../bindings/include/lexcount.h)). Compilez la bibliothèque partagée une seule fois avec `cargo build --release --locked --features ffi,parallel --lib`.

### Python & Node.js / TypeScript

Compilez les paquets natifs pour l'hôte depuis le dépôt (requiert Rust, Python 3.11+, Node 20+, npm ; sans CMake/C++) :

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
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(counts, spans, profile["total"], profile["sections"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Hello world"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "bonjour le monde"]);
  console.log(counts, counter.tokenSpans("hello world"));
  console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Hello world"));
  const stream = counter.stream();
  try {
    stream.push("Hello ");
    console.log(stream.push("world"), stream.finish());
  } finally {
    stream.close();
  }
} finally {
  counter.close();
}
// Prend en charge Explicit Resource Management (`using counter = ...`) sous TypeScript 5.2+ / Node 24+.
```

Python et Node peuvent télécharger les fichiers de tokenisation pendant la préparation. Consultez les définitions de types. [Python `.pyi`](../../bindings/python/lexcount/__init__.pyi) · [TypeScript `.d.ts`](../../bindings/node/index.d.ts)

```python
from lexcount import cache
cache.install("Qwen/Qwen3-8B", "./tokenizers")
```

```js
import { installTokenizer } from "lexcount-native/cache";
await installTokenizer("Qwen/Qwen3-8B", "./tokenizers");
```

Pour les tokenizers locaux, utilisez `Counter.from_tokenizer_file` en Python et `Counter.fromTokenizerFile` dans Node.

### C, C++17, Swift, Ruby & Go

| Langage | Point d'entrée | Exemple |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](../../bindings/include/lexcount.h) | Libérez les chaînes JSON renvoyées avec `lexcount_v2_free` et les tableaux de `uint64_t` alloués par la bibliothèque avec `lexcount_v2_free_u64_array`. Appelez `lexcount_v2_close` une seule fois par compteur, une fois tous les appels terminés. |
| **C++17** | [bindings/cpp/lexcount.hpp](../../bindings/cpp/lexcount.hpp) | Wrapper RAII header-only (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](../../bindings/swift/Package.swift) | Paquet SwiftPM (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](../../bindings/ruby/lib/lexcount.rb) | Wrapper avec la gem `Fiddle` (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](../../bindings/go/lexcount.go) | Wrapper cgo idiomatique (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

```cpp
// C++17 (header-only : -Ibindings/include -Ibindings/cpp -llexcount)
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift (paquet SwiftPM dans bindings/swift)
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby (bindings/ruby, nécessite la gem fiddle)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (module cgo dans bindings/go)
package main

import (
    "fmt"
    "log"

    lexcount "github.com/lexcount/lexcount/bindings/go/v2"
)

func main() {
    c, err := lexcount.Open("gpt-4o", "", true)
    if err != nil {
        log.Print(err)
        return
    }
    defer c.Close()
    tokens, err := c.TextTokens("hello world")
    if err != nil {
        log.Print(err)
        return
    }
    fmt.Println(tokens) // 2
}
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # génère dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # génère dist/lexcount-wasm-slim-2.0.0.tgz (sans tables OpenAI intégrées)
```

WASM expose les tokeniseurs intégrés, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, le comptage par lots, le découpage, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, les vérifications de contexte et de coût, `imageBytesJson` et `audioBytesJson` pour les données encodées, `videoJson` pour les métadonnées vidéo ainsi que tous les adaptateurs de requêtes structurées. Voir [Guide des fonctionnalités — WebAssembly](../application.md#webassembly). Les paquets `wasm` et `wasm-slim` n’incluent pas l’analyse des PDF.

## CLI et cache de tokeniseurs hors ligne

```sh
cargo install --path . --locked --features cli,parallel

# Provisionner, vérifier, nettoyer ou empaqueter des artefacts vérifiés (utilise --cache, LEXCOUNT_CACHE ou le cache par défaut du système)
lexcount cache install Qwen/Qwen3-8B                               # utilise HF_TOKEN s'il est défini pour les dépôts restreints
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune --dry-run
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# Inspecter les modèles, compter texte/dépôts, budgétiser/découper, estimer, profiler, chiffrer et comparer
lexcount info gpt-4o                                               # limites, capacités et tarifs du modèle
lexcount -q text gpt-4o "hello world"                              # compteur brut (`2`) pour les scripts shell
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # détecte automatiquement les JSON canonique, OpenAI, Anthropic ou Gemini
lexcount token-spans gpt-4o "hello world"                          # intervalles d'octets UTF-8 exacts par token
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # calcul de coût par options directes (ou JSON sur stdin)
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200 --override-model
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
lexcount context gpt-4o 120000 4096
lexcount dimensions gpt-4o 1024 768 --detail low
lexcount pdf claude-sonnet-4-6 tests/fixtures/two-pages.pdf
lexcount audio-file gpt-realtime-2.1 tests/fixtures/silence.wav input --allow-resample
lexcount video gpt-6.3-astra 2000 --fps 2 --width 768 --height 432 --detail original
lexcount audio gpt-6.3-astra 96000 48000 input
lexcount video amazon.nova-lite-v1:0 30000
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

Les exemples Astra portent sur une seule lecture de deux secondes avant compression de la vidéo. L’estimation est de 1 616 tokens de contexte pour les images et de 20 pour l’audio. L’audio représente 40 unités d’entrée facturables. Consultez [l’exemple de tarification Astra](../application.md#gpt-63-astra-video-reads).

`lexcount cache prune --dry-run` affiche les fichiers SHA-256 corrompus ou orphelins et les anciens fichiers temporaires à supprimer. Retirez `--dry-run` pour procéder au nettoyage. Les autres fichiers et les répertoires non vides sont conservés.

## Pour les agents IA et l'automatisation

- Consultez [llms.txt](../../llms.txt) pour un index compact et lisible par machine de chaque API, invariant, binding et commande CLI.
- Consultez [AGENTS.md](../../AGENTS.md) avant de modifier le code, d'ajouter des modèles ou d'étendre l'ABI C et les bindings.

## Tests et vérification

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # inclut le balayage exhaustif Claude de 39 850 entrées
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[Vérification](../verification.md) · [Architecture](../architecture.md) · [Journal des modifications](../../CHANGELOG.md) · [Contribuer](../../CONTRIBUTING.md) · [Sécurité](../../SECURITY.md) · [Licence](../../LICENSE) · [Mentions](../../NOTICE)
