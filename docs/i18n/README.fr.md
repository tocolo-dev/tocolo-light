# Tocolo

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · **Français** · [한국어](README.ko.md)

Tocolo (prononcé « toko-lo ») tire son nom de *Token Counting Locally*. Il compte les tokens sur votre machine. Avant l’envoi, vous pouvez vérifier qu’une requête tient dans la fenêtre de contexte, découper des documents pour produire des embeddings ou estimer le coût. La bibliothèque Rust, la CLI et les interfaces pour les autres langages utilisent le même moteur. Le décompte ne nécessite ni clé d’API ni poids du modèle.

Le [catalogue](../models.md) recense **504 identifiants de modèles**, alias compris. Pour le texte brut, le décompte est exact dans 39 cas avec les encodages intégrés et dans 238 autres après installation du tokenizer correspondant. Pour les 227 identifiants restants, Tocolo fournit une estimation. [Comment nous mesurons la couverture](../coverage.md)

## Essai à la racine du dépôt · résultat attendu `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

Si le répertoire `tocolo` se trouve à côté de celui de votre projet, ajoutez cette dépendance. Réutilisez le compteur entre les appels. Les plages d’octets renvoyées par `token_spans` peuvent commencer ou se terminer au milieu d’un caractère UTF-8.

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

[Créez et installez le paquet wheel](../examples.md#python--nodejs--typescript), puis comparez le nombre de tokens d’un texte brut et celui d’une requête structurée.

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

**Dans une application, ouvrez un compteur par modèle.** Réutilisez-le pour chaque requête et fermez-le à l’arrêt de l’application. Un [pool de compteurs](../application.md#counter-lifetime) permet de partager les données du tokenizer entre modèles.

Quand vous modifiez un long prompt, passez chaque version complète à [`counter.recount(text)`](../application.md#edited-documents). Si la segmentation le permet, le compteur réutilise les décomptes des passages inchangés. [Versions et méthodes par langage](../bindings.md)

[Migrer depuis Lexcount](../migration.md)

## Interpréter le résultat

- `exact` — Le décompte du texte correspond à celui du tokenizer local sélectionné.
- `formula` — Une règle propre au modèle convertit des données comme les dimensions d’une image en tokens.
- `estimate` — Le décompte repose sur un tokenizer reconstitué, un modèle de substitution, un échantillonnage ou une règle de repli.

Consultez les champs `quality` et `method` du résultat. Activez `exact_text: true` pour refuser les estimations de texte brut. Le format de la conversation, les outils et les médias peuvent influer sur le total indiqué par le fournisseur. Si votre modèle ne figure pas au catalogue, [chargez votre propre tokenizer](../application.md#bring-your-own-tokenizer).

## Pour aller plus loin

- [Exemples pour Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly et la CLI](../examples.md)
- [Requêtes, traitement par lots, découpage et tarification](../application.md)
- [Limites des modèles d’embeddings, images, PDF, audio et vidéo](../multimodal.md)
- [Étude des tokenizers de modèles coréens](../studies/korean-tokenizers.md)
- [Historique des performances](../benchmarks.md) · [Vérification](../verification.md) · [Contribuer](../../CONTRIBUTING.md) · [Licence MIT](../../LICENSE)
