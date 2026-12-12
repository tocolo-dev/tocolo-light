# Lexcount

[English](../../README.md) · [中文](README.zh-CN.md) · [日本語](README.ja.md) · [Español](README.es.md) · **Français** · [한국어](README.ko.md)

Lexcount compte les tokens en local. Avant l’envoi, vous pouvez vérifier qu’une requête tient dans la fenêtre de contexte, découper des documents pour créer des plongements vectoriels ou estimer le coût. La bibliothèque Rust, la CLI et les interfaces des autres langages partagent le même moteur. Le calcul ne nécessite ni clé d’API ni poids du modèle.

Le [catalogue](../../docs/models.md) recense **504 identifiants de modèles**, alias compris. Pour le texte brut, 39 permettent un calcul exact avec les encodages intégrés et 238 autres après installation du tokenizer correspondant. Les 227 restants fournissent des estimations. [Méthode de mesure de la couverture](../../docs/coverage.md)

## Essai à la racine du dépôt · résultat attendu `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

Si le répertoire lexcount se trouve à côté de celui de votre projet, ajoutez cette dépendance. Réutilisez le compteur entre les appels. Les bornes des intervalles d’octets peuvent tomber au milieu d’un caractère UTF-8.

```toml
[dependencies]
lexcount = { path = "../lexcount" }
```

```rust
use lexcount::{Counter, Options};

fn main() -> Result<(), lexcount::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[Créez et installez le paquet wheel](../../docs/examples.md#python--nodejs--typescript), puis comparez le décompte du texte brut avec celui d’une requête structurée.

```python
from lexcount import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**Dans une application, ouvrez un compteur par modèle.** Réutilisez-le pour chaque requête et fermez-le à l’arrêt de l’application. Un [pool de compteurs](../application.md#counter-lifetime) permet de partager les données du tokenizer entre modèles.

Pour modifier un long texte, passez chaque version complète à [`counter.recount(text)`](../application.md#edited-documents). Si la segmentation le permet, le compteur réutilise les résultats des passages inchangés. [Versions et méthodes par langage](../bindings.md)

## Interpréter le résultat

- `exact` — Le décompte du texte correspond à celui du tokenizer local sélectionné.
- `formula` — Une règle propre au modèle convertit des données comme les dimensions d’une image en tokens.
- `estimate` — Le résultat repose sur une reconstruction, un modèle de substitution, un échantillonnage ou une règle de repli.

Consultez les champs `quality` et `method` du résultat. Activez `exact_text: true` pour refuser les estimations de texte brut. Le format du dialogue, les outils et les médias peuvent modifier le total du fournisseur. Pour un modèle absent du catalogue, [chargez votre propre tokenizer](../../docs/application.md#bring-your-own-tokenizer).

## Pour aller plus loin

- [Exemples pour Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly et la CLI](../../docs/examples.md)
- [Requêtes, traitement par lots, découpage et tarification](../../docs/application.md)
- [Limites des modèles de plongement, images, PDF, audio et vidéo](../../docs/multimodal.md)
- [Étude des tokenizers de modèles coréens](../../docs/studies/korean-tokenizers.md)
- [Historique des performances](../../docs/benchmarks.md) · [Vérification](../../docs/verification.md) · [Contribuer](../../CONTRIBUTING.md) · [Licence MIT](../../LICENSE)
