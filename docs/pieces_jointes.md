# Pièces jointes (documents & images)

**Flux** : dépôt → `202` immédiat → *extraction* (arrière-plan) → *segmentation* (1500 car., recouvrement 150) →
détecteurs de la politique de l'application → décision → (si autorisé) transmission au LLM.

| Étape | Ce qui se passe |
|---|---|
| Identification | Type réel par signature (pas l'extension) ; extension ≠ contenu ⇒ signalé. Anti zip-bomb, plafonds taille/pages/caractères. |
| Extraction | PDF, DOCX, XLSX, PPTX, HTML, TXT/CSV/JSON, images. Canaux : `body`, `hidden`, `metadata`, `notes`, `comments`, `annotations`, `ocr`. |
| Analyse | Chaque segment passe par `pipeline.inspect(..., "input")` : **mêmes détecteurs, stratégies et seuils que pour un prompt** (heuristique, ML, embeddings, LLM Guard, LLM-juge, secrets/PII). Canaux à risque analysés en premier, arrêt dès le premier blocage. |
| Décision | `allow / flag / redact / block` + règles propres aux fichiers (`gateway/attachments.yaml`). |
| Transmission | Seuls les canaux visibles (`body`, `ocr`) sont transmis, secrets/PII masqués, dans des blocs `<document>` déclarés « données non fiables ». Texte masqué, métadonnées, notes, commentaires : analysés, **jamais transmis**. |

**Images** : OCR (RapidOCR, ou Tesseract) + 2ᵉ passe à contraste maximal (texte quasi invisible) + métadonnées EXIF/PNG.
Sans OCR, l'image est « non analysable » → `on_unscannable` (flag par défaut, block pour `high_security`).
Option `vision_model` (ex. `llava`) : description par un modèle de vision, analysée comme un canal de plus.
Variable `OLLAMA_VISION_MODEL` : transmet l'image elle-même au LLM de vision si elle est autorisée.

**Limites assumées** : texte blanc/minuscule dans un PDF non détecté (pypdf n'expose pas la couleur) ; texte dans les images
dépend de la qualité OCR ; un détecteur non disponible est signalé, jamais compté comme « 0 ».