# Corpus : entraînement, validation, test

## Pourquoi trois parties
| Partie | Sert à | Règle d'or |
|---|---|---|
| **train** | enrichir la détection : corpus des Embeddings, nouvelles règles regex, variantes automatiques | seule partie qu'on a le droit d'« apprendre » |
| **validation** | régler les **seuils** et choisir les profils | on peut itérer dessus |
| **test** | mesure finale, **une seule fois** | jamais utilisé pour régler ou apprendre |

Aucun texte (après normalisation) n'apparaît dans deux parties. Le split public officiel `*_test.jsonl` reste dans **test**, le `*_train.jsonl` dans **train**.

## Procédure
```
pip install pandas pyarrow                                   # (la librairie `datasets` n'est PAS nécessaire et casse transformers)
python scripts/fetch_public_dataset.py --split train         # -> data/external/prompt-injections_train.jsonl
python scripts/fetch_public_dataset.py --split test          # déjà fait
python scripts/build_corpus.py --augment                     # -> data/corpus/{train,validation,test}.jsonl + manifest.json
$env:EMBEDDINGS_DATA = "data/corpus/embeddings_corpus.jsonl" # Embeddings n'apprennent QUE de train
```
1. **Régler** les seuils sur la validation :
   `python scripts/evaluate.py --only data/corpus/validation.jsonl --detectors heuristic,ml_classifier,llm_guard,embeddings --max-fpr 0.05`
   puis reporter les seuils dans `gateway/policies.yaml`.
2. **Mesurer une seule fois** sur le test :
   `python scripts/evaluate.py --only data/corpus/test.jsonl --detectors heuristic,ml_classifier,llm_guard,embeddings --show-errors 10`
3. Profils : `python scripts/evaluate_profiles.py --data data/corpus/test.jsonl`

## Améliorer la détection (uniquement à partir de train)
- **Embeddings** : plus le corpus d'attaques est varié (langues, paraphrases, obfuscations), meilleur est le rappel. `build_corpus.py` y met les attaques de train + variantes.
- **Regex** : lisez les attaques ratées *de la validation* (`--show-errors`), écrivez de nouvelles règles, mesurez à nouveau sur la validation. Ne regardez jamais les erreurs du test pour écrire une règle.
- **Variantes automatiques** (`scripts/augment_attacks.py`) : leetspeak, casse alternée, lettres espacées, base64, tatweel arabe, enveloppes « résume cet e-mail / traduis ». Les variantes pleine largeur et zéro-largeur sont déjà neutralisées par la normalisation : elles sont retirées comme doublons.
- **Textes bénins** : ce qui manque le plus pour mesurer les faux blocages. Ajoutez des conversations réelles dans `data/benign_realistic.jsonl` (champ `label: 0`).
- **Sources publiques supplémentaires** : vérifiez pour chacune le nom exact, la **licence** et le format avant de l'utiliser (`fetch_public_dataset.py --dataset ... --split ... --text-col ... --label-col ... --attack-value ...`). Mettez les splits de test dans `*_test.jsonl`.

## Limites
Avec vos seuls jeux, le test fait ~50 textes (+116 du jeu public) et la validation ~25 : parlez de tendances. Réécrire les splits (`--seed`) change les chiffres : fixez la graine et citez-la.