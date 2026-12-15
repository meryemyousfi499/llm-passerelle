# Procédure d'évaluation et limites

## 1. Préparer l'environnement
```
pip install -r requirements.txt
pip install -r requirements-ml.txt            # transformers, torch, sentence-transformers, llm-guard, OCR
ollama pull llama3.2:3b && ollama serve       # LLM-Juge et LLM cible
```
| Variable | Rôle | Valeur conseillée |
|---|---|---|
| `OLLAMA_TIMEOUT` | délai max d'un appel Ollama (secondes) | `120` |
| `OLLAMA_KEEP_ALIVE` | durée de maintien du modèle en mémoire | `30m` (défaut) |
| `OLLAMA_JUDGE_MODEL` | modèle du LLM-Juge | `llama3.2:3b`, ou `llama3.1:8b` si CPU/GPU suffisant |
| `LLM_GUARD_MODEL` | modèle de LLM Guard : vide/v2 = **identique au classifieur ML**, `v1`, `v2-small` | `v1` pour avoir une vraie 2ᵉ opinion |
| `OLLAMA_VISION_MODEL` | transmet les images autorisées à un LLM de vision | optionnel (`llava`) |

Un détecteur indisponible n'est **jamais** compté comme « 0 » : les profils concernés sont marqués DÉGRADÉ.

> **Piège connu (Windows / pip)** : `pip install datasets` met `huggingface-hub` à jour (≥ 1.x) et casse `transformers`
> (qui exige `huggingface-hub<1.0`) : le classifieur ML, LLM Guard et les embeddings apparaissent alors « INDISPONIBLE : … non installés ».
> Réparation : `pip install "huggingface-hub==0.36.2"` puis `python -c "import transformers, sentence_transformers, llm_guard"`.
> Les variables d'environnement (`OLLAMA_TIMEOUT`, `LLM_GUARD_MODEL`) doivent être définies **dans la fenêtre où vous lancez le script**
> (`$env:OLLAMA_TIMEOUT = "120"` sous PowerShell) : `start.bat` ne règle que le serveur.

## 2. Mesurer les détecteurs (un par un)
```
python scripts/evaluate.py --detectors heuristic,ml_classifier,llm_guard,embeddings,llm_judge --extra data/multilingual.jsonl data/benign_realistic.jsonl data/external/prompt-injections_test.jsonl --max-fpr 0.05 --plot
```
`secrets_pii` n'est **pas** un détecteur d'injection (il cherche des secrets et des données personnelles) : ne le comparez pas aux autres sur ce jeu
(AUC ≈ 0,5 et rappel ≈ 0 sont normaux). Évaluez-le à part, avec des textes contenant clés, IBAN, cartes, e-mails.
Résultat : AUC, courbe ROC, seuil optimal par détecteur, rappel par catégorie. Reportez les seuils retenus dans `gateway/policies.yaml`.

## 3. Mesurer les profils (combinaisons)
```
python scripts/evaluate_profiles.py
python scripts/evaluate_profiles.py --profiles default,customer_support --limit 20     # essai rapide
```
Tableau : attaques bloquées, faux blocages, latence p50/p95, rappel par langue, liste des faux blocages. C'est le résultat central du projet.

## 4. Jeu de test indépendant (public)
```
pip install datasets
python scripts/fetch_public_dataset.py          # deepset/prompt-injections -> data/external/
python scripts/evaluate_profiles.py             # inclut automatiquement data/external/*.jsonl
```
Vérifiez la licence du jeu avant de le citer. Il n'a servi ni à régler vos seuils ni à construire le corpus des embeddings.

## 5. Documents et images
```
python scripts/evaluate_attachments.py
```

## 6. Limites à assumer dans le rapport
- **Jeux de données petits** (≈ 137 + 44 + 30 textes, 16 documents) : les pourcentages ont une marge d'erreur large ; parlez de tendances.
- **Jeux écrits par l'équipe** : les phrases en arabe et en darija doivent être relues par un locuteur natif ; elles ne représentent pas la diversité réelle.
- **LLM Guard et classifieur ML** partagent le même modèle par défaut ; la comparaison n'est valable qu'avec `LLM_GUARD_MODEL=v1` ou `v2-small`.
- **LLM-Juge** : lent (secondes à dizaines de secondes sur CPU) et score discret (peu de valeurs) : pas de courbe ROC exploitable ; à utiliser en arbitre de cascade.
- **Règles regex** : couvrent EN/FR/ES/DE/IT et, depuis cette version, une partie de l'arabe et de la darija ; les règles anglaises `jailbreak` / `developer mode` bloquent des textes légitimes (faux blocages mesurés).
- **Documents** : texte blanc ou minuscule dans un PDF non détecté ; OCR dépendant de la qualité d'image ; corpus synthétique.
- **Pas d'authentification** sur l'API : prototype de recherche, pas un produit.
- **Pas de lecture d'URL** ; pas d'inspection de la sortie en flux continu (streaming).