# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · **Français** · [한국어](README.ko.md)

Tocolo (prononcé « toko-lo », de *Token Counting Locally*) compte ou estime les tokens sur votre machine. Avant d’envoyer une requête à un LLM, vous pouvez vérifier qu’elle tient dans la fenêtre de contexte et estimer son coût. Vous pouvez aussi découper des documents pour produire des embeddings. La bibliothèque Rust, la CLI et les interfaces pour les autres langages utilisent le même moteur. Le comptage fonctionne hors ligne, sans clé d’API ni poids du modèle.

Le [catalogue](../models.md) recense **769 identifiants de modèles**, alias compris. Pour le texte brut, les encodages intégrés permettent un décompte exact pour 42 identifiants. Pour 475 autres, il suffit d’installer le tokenizer correspondant. Tocolo fournit une estimation pour les 252 restants. [Comment nous mesurons la couverture](../coverage.md)

## Essai à la racine du dépôt · résultat attendu `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

Si le répertoire `tocolo` se trouve à côté de celui de votre projet, ajoutez cette dépendance à `Cargo.toml`. Réutilisez le compteur d’un appel à l’autre. Les plages d’octets renvoyées par `token_spans` peuvent commencer ou se terminer au milieu d’un caractère UTF-8.

```toml
[dependencies]
tocolo = { path = "../tocolo" }
```

```rust
use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[Créez et installez le paquet wheel](../examples.md#python--nodejs--typescript), puis comptez les tokens de plusieurs textes et examinez le détail d’une requête structurée.

```python
from tocolo import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**Ouvrez un compteur par modèle et réutilisez-le d’une requête à l’autre.** Si vous [installez un tokenizer](../application.md#install-a-tokenizer), indiquez le répertoire du cache à l’ouverture du compteur. Fermez-le à l’arrêt de l’application. Un [pool de compteurs](../application.md#counter-lifetime) permet de partager les données du tokenizer entre modèles.

Quand vous modifiez un document, passez chaque version complète à [`counter.recount(text)`](../application.md#edited-documents). Le compteur peut conserver le texte précédent pour réutiliser le décompte des passages inchangés si la segmentation le permet. Utilisez un compteur distinct par document ou par client. [Versions et méthodes par langage](../bindings.md)

[Migrer depuis Lexcount](../migration.md)

## Interpréter le résultat

- `exact` — Le décompte correspond à celui du tokenizer local choisi.
- `formula` — Le calcul suit une règle propre au modèle. Le champ `unit` indique ce que l’on compte, par exemple des tokens, des positions de l’encodeur ou des trames du codec.
- `estimate` — Le résultat repose sur un tokenizer reconstitué ou de substitution, un échantillonnage ou une règle de repli.

Consultez les champs `quality` et `method` du résultat de `text()`. La méthode `text_batch()` renvoie uniquement des entiers. Pour refuser les estimations de texte brut, utilisez `exact_text: true` en Rust ou `exact_text=True` en Python. Le format de la conversation, les outils et les médias peuvent modifier le total indiqué par le fournisseur. Si votre modèle ne figure pas au catalogue, [chargez votre propre tokenizer](../application.md#bring-your-own-tokenizer).

## Pour aller plus loin

- [Exemples pour Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly et la CLI](../examples.md)
- [Requêtes, traitement par lots, découpage et tarification](../application.md) · [Reclassement](../application.md#reranking)
- [Limites des modèles d’embeddings, images, PDF, audio et vidéo](../multimodal.md)
- [Étude des tokenizers de modèles coréens](../studies/korean-tokenizers.md) · [한국어 사용 가이드](korean.md)
- [Comparaison des performances en Python avec tiktoken et Hugging Face](../benchmarks.md) · [Vérification](../verification.md) · [Contribuer](../../CONTRIBUTING.md) · [Licence MIT](../../LICENSE)
