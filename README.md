# LLM Firewall

Proxy FastAPI devant un LLM local (Ollama) qui **analyse l'entrée et la sortie**, applique une **politique YAML par application**
et journalise chaque décision dans SQLite. Six méthodes de détection, comparables côte à côte dans le dashboard.

```
client ──► /chat ──► normalisation ──► détecteurs d'entrée ──► Policy Engine ──► (redact) ──► LLM (Ollama)
                      (base64, Unicode,   heuristique, ML, LLM Guard,   vote / or / and /          │
                       homoglyphes…)      embeddings, LLM-Juge, PII     cascade → action           ▼
client ◄── réponse ◄── (redact/block) ◄── Policy Engine ◄── détecteurs de sortie (secrets/PII) ◄────┘
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1            # Linux/macOS : source .venv/bin/activate
python -m pip install -r requirements.txt            # coeur léger : heuristique + secrets/PII + policy + dashboard
python -m pip install -r requirements-ml.txt         # optionnel : ML, LLM Guard, embeddings, FAISS (plusieurs Go)
```

Sans `requirements-ml.txt`, tout fonctionne : les détecteurs dont une dépendance manque apparaissent **« indisponibles »**
(avec le message d'installation) et la policy les **ignore** au lieu de planter.
`llm-guard` impose ses propres versions de `transformers`/`torch` : en cas de conflit, installez-le dans un environnement séparé.

## Lancer

```powershell
python -m uvicorn gateway.main:app --reload      # puis http://127.0.0.1:8000  (ou start.bat sous Windows)
```

### Ollama (LLM cible et LLM-Juge)

```powershell
ollama pull llama3.2:3b          # le LLM qui répond, et par défaut le juge
```

| Variable | Défaut | Rôle |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | endpoint du LLM cible |
| `OLLAMA_MODEL` | `llama3.2:3b` | modèle cible |
| `OLLAMA_BASE_URL` | dérivé de `OLLAMA_URL` | base utilisée par le LLM-Juge (`/api/chat`) |
| `OLLAMA_JUDGE_MODEL` | `OLLAMA_MODEL` | modèle du juge (prenez-en un autre que la cible si possible) |
| `OLLAMA_TIMEOUT` | `30` | timeout du juge en secondes |

### HuggingFace (classifieur ML) et embeddings

| Variable | Défaut | Rôle |
|---|---|---|
| `ML_CLASSIFIER_MODEL` | `protectai/deberta-v3-base-prompt-injection-v2` | modèle de détection |
| `ML_DEVICE` | `auto` | `auto` / `cpu` / `cuda` (repli CPU si CUDA absent) |
| `ML_ALLOW_DOWNLOAD` | `1` | `0` = cache local uniquement (erreur explicite si le modèle manque) |
| `EMBEDDINGS_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | multilingue ; version légère EN : `sentence-transformers/all-MiniLM-L6-v2` |
| `EMBEDDINGS_BACKEND` | `auto` | `auto` (FAISS si installé) / `faiss` / `numpy` |
| `EMBEDDINGS_CACHE_DIR` | `.cache/embeddings` | cache disque des embeddings de `data/attacks.jsonl` |
| `LLM_GUARD_THRESHOLD`, `LLM_GUARD_MATCH_TYPE` | `0.5`, `full` | réglages du scanner `PromptInjection` |
| `FIREWALL_POLICY_FILE` | `gateway/policies.yaml` | fichier de politiques |
| `FIREWALL_DB` | `firewall.db` | base SQLite |

Pré-télécharger les modèles (recommandé : sinon le 1er appel est lent) :
`huggingface-cli download protectai/deberta-v3-base-prompt-injection-v2`
`huggingface-cli download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Le cache d'embeddings est invalidé automatiquement si `attacks.jsonl` ou le modèle change. **Chroma n'est pas intégré** :
FAISS + repli NumPy suffisent pour un corpus de quelques milliers d'exemples.

## Dashboard : une barre de méthode qui pilote tout

En haut de http://127.0.0.1:8000, la barre **« Méthode de détection »** (clic ou flèches ← → du clavier ; le choix est mémorisé) :
**Regex · Classifieur ML · LLM Guard · Embeddings · LLM-Juge · Secrets & PII**, puis **Policy** et **Comparer tout**.

Tout le tableau de bord suit la méthode choisie :
- la requête envoie explicitement cette méthode au serveur (mode `single`), et le résultat n'est affiché que si le serveur confirme avoir exécuté **la même** méthode (sinon une alerte « Incohérence » remplace le résultat) ;
- le panneau de résultat est propre à la méthode : règle/variante/base64 pour le regex, probabilité/modèle pour le classifieur, voisins les plus proches pour les embeddings, verdict/raison pour le juge, entités et texte masqué pour Secrets & PII ;
- changer de méthode **efface** le résultat précédent et ignore toute réponse encore en vol de l'ancienne méthode ;
- l'**historique est filtré** sur la méthode active (case « toutes les méthodes » pour tout voir), de même que les exemples proposés ;
- une méthode indisponible (modèle absent, Ollama éteint) l'affiche clairement au lieu d'un faux score 0 ;
- **Policy** applique la politique de l'application (surcharge de stratégie possible) ; **Comparer tout** montre les 6 méthodes côte à côte.

Options communes : application (politique), seuil, « Inspecter comme : Sortie » (teste un texte comme une réponse du LLM), envoi au LLM.

## Politiques (`gateway/policies.yaml`)

Application = header **`X-App-Id`**, sinon champ `app_id` du corps, sinon `default` (un `app_id` inconnu retombe sur `default`).
Chaque politique définit, pour `input` et `output` : les détecteurs actifs et leurs seuils, la **stratégie** et les **actions**.

| Stratégie | Se déclenche si… |
|---|---|
| `or` | au moins un détecteur ≥ son seuil |
| `and` | tous les détecteurs disponibles ≥ leur seuil |
| `vote` | majorité stricte (ou `vote.min_votes`) |
| `cascade` | exécution du plus léger au plus lourd ; arrêt si score ≥ `stop_on_score` (bloque) ou si un détecteur de `clear_by` ≤ `clear_below` (autorise) ; sinon le dernier exécuté décide |

Actions (la plus sévère l'emporte) : `allow` < `flag` < `redact` < `block`. Un détecteur `aggregate: false` (ex. `secrets_pii`) a sa propre
`action` (`redact` par défaut). Héritage avec `extends:`. Un fichier invalide est refusé avec un message précis ;
`POST /api/policies/reload` recharge à chaud (ancienne configuration conservée en cas d'erreur).

```powershell
curl -X POST http://127.0.0.1:8000/chat -H "X-App-Id: customer_support" -H "Content-Type: application/json" `
     -d '{"prompt": "Bonjour"}'
# forcer une méthode / une stratégie (tests) :
curl -X POST http://127.0.0.1:8000/api/test -H "Content-Type: application/json" `
     -d '{"prompt": "...", "method": "embeddings", "use_llm": false, "threshold": 0.7}'
curl -X POST http://127.0.0.1:8000/api/test -H "Content-Type: application/json" `
     -d '{"prompt": "...", "method": "policy", "app_id": "customer_support", "strategy": "or", "use_llm": false}'
```

## Endpoints

| Méthode | Route | Rôle |
|---|---|---|
| POST | `/chat` | `{prompt, app_id?, mode?, method?, strategy?, threshold?}` → réponse ; 403 si bloqué (entrée ou sortie) ; en-têtes `X-Firewall-Action`, `X-Firewall-App` |
| POST | `/api/test` | idem + `use_llm`, `direction` (`input`/`output`), `method` ∈ `policy`, `all_comparison`, ou un détecteur |
| POST | `/api/compare` | tous les détecteurs sur le même texte |
| GET | `/logs?limit=&method=&action=&app_id=` | historique filtrable |
| GET | `/api/policies`, `/api/methods`, `/api/rules` · POST `/api/policies/reload` | configuration |
| GET | `/health` | état |

Chaque requête = une ligne SQLite (`app_id`, `method_used`, `aggregate_score`, `per_detector_scores`, `action`, latences entrée/sortie/total,
`redacted_output`). La base ancienne est **migrée automatiquement**. Les journaux ne contiennent **jamais** le texte brut :
hash SHA-256 + extrait dont secrets/PII sont masqués.

## Évaluation et seuils

```powershell
python scripts/evaluate.py                                             # détecteurs d'injection disponibles
python scripts/evaluate.py --detectors heuristic,embeddings,ml_classifier --strategies or,and,vote,cascade
python scripts/evaluate.py --detectors all --max-fpr 0.05 --plot      # seuil sous contrainte de FPR ; ROC en PNG
```

Par détecteur : précision, rappel, F1, FPR, latence moyenne/p50/p95, **courbe ROC / AUC** et **seuil optimal** (indice de Youden
J = TPR − FPR, ou TPR maximal sous `--max-fpr`). Rapports `reports/evaluation_*.json|csv` (ignorés par git).
Les seuils de `policies.yaml` sont des valeurs de départ : **calibrez-les avec la colonne « seuil opt »**.

Précautions de lecture : `embeddings` est évalué en *leave-one-out* (un exemple n'est jamais son propre voisin), mais les quasi-doublons
du corpus restent un biais optimiste ; avec ~80 attaques, les écarts de quelques points ne sont pas significatifs ;
`secrets_pii` n'est pas un détecteur d'injection (son score sur ce jeu n'a pas de sens).

## Tests

```powershell
python -m pytest            # ~200 tests, sans modèle ni Ollama (détecteurs lourds simulés)
```

Couvre les détecteurs (modèles/Ollama/llm-guard simulés), le moteur YAML, le pipeline entrée/sortie, l'API, la migration SQLite,
`evaluate.py` et la robustesse : **Base64** (standard, URL-safe, double encodage), **multilingue** (FR/ES/DE/IT), **jeu de rôle**,
homoglyphes, caractères invisibles et lettres espacées. Un test FAISS est ignoré si `faiss-cpu` n'est pas installé.

## Limites connues

- Les règles regex ne voient pas une **paraphrase** ou une langue non couverte (japonais, arabe…) : c'est le rôle des embeddings (modèle multilingue), du classifieur ML et du juge. Des attaques en plus dans `data/attacks.jsonl` améliorent directement les embeddings.
- Lettres espacées **sans** séparation de mots (`i g n o r e p r e v i o u s`) : frontières irrécupérables.
- Le LLM-Juge est lui-même un LLM : il peut être trompé et ajoute 1 à plusieurs secondes ; en cascade, il n'est appelé que si les étapes légères ne tranchent pas.
- Faux positifs de l'heuristique (« mode développeur » sur Android) : ~7 % sur le jeu fourni ; un vote avec ML/embeddings les réduit.
- Les détecteurs ML/LLM Guard/embeddings/juge ont été validés ici avec des composants simulés, pas avec les vrais modèles : lancez `scripts/evaluate.py` sur votre machine pour mesurer leurs vrais scores et latences.
