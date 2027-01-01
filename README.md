# MaintiDoc — prototype RAG documentaire multimodal

MaintiDoc est un prototype pédagogique qui indexe des manuels PDF dans PostgreSQL/PGVector et permet de les interroger dans une interface conversationnelle Streamlit. Le prototype extrait le texte et les tableaux, demande à un modèle vision local de décrire les figures, puis affiche les références récupérées sous chaque réponse. Une photo peut aussi être jointe à une question.

MaintiDoc est une aide documentaire expérimentale. Il ne pilote aucun équipement, ne garantit pas un diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.

## Architecture du système

![Architecture MaintiDoc — assistant documentaire multimodal et agentique](docs/maintidoc_architecture.png)

L'image présente les surfaces client Web/Streamlit, Telegram et Agent MCP, le backend FastAPI sécurisé, l'orchestration LangGraph, le RAG multimodal, le modèle vision-langage, les outils MCP de maintenance et les services de données. La source de données principale est PostgreSQL/PGVector, les tickets sont stockés dans SQLite, les modèles locaux sont servis par Ollama et les services sont regroupés avec Docker Compose.

## Fonctions implémentées

- Chargement de plusieurs PDF et indexation de leur texte, tableaux détectés et figures.
- Descriptions de figures générées par Ollama et indexées avec le texte pour permettre leur recherche.
- Embeddings CLIP image et texte multilingue dans une table PGVector séparée, avec fusion des résultats textuels et visuels par Reciprocal Rank Fusion.
- Embeddings textuels locaux multilingues (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` par défaut) et stockage PGVector.
- Interface de chat avec historique de conversation et ajout d'une photo.
- Workflow borné LangGraph : recherche documentaire, analyse de la photo jointe pendant la génération de la réponse (sans appel vision de pré-description), transmission des figures retenues au modèle vision, génération JSON validée par Pydantic et rejet des identifiants de citation absents des résultats. Si le modèle omet des citations, en invente ou ne cite pas les pages pertinentes, les références récupérées sont complétées automatiquement et cette limite est signalée.
- Prompts actifs versionnés dans `prompts/`.
- Références affichant identifiant, document, page, type de contenu et figure source le cas échéant.
- OCR facultatif pour les PDF numérisés si Tesseract est installé.

La recherche d'images combine les descriptions générées et les vecteurs CLIP. Les embeddings d'images et les requêtes textuelles sont calculés dans le même espace multimodal; une photo ajoutée au chat peut aussi être comparée visuellement aux figures indexées. La photo fournie reste une observation et n'est pas présentée comme une source documentaire.

## Prérequis

- Python 3.11
- Docker avec Docker Compose
- Ollama installé localement
- PostgreSQL avec pgvector (le service Docker Compose du dépôt)
- Mémoire et espace disque pour télécharger les modèles locaux

## Démarrage sous Windows

Dans PowerShell, depuis le dépôt :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ollama doit répondre sur `http://localhost:11434`. Si son service n'est pas déjà lancé par l'application Ollama, démarrez `ollama serve` dans un autre terminal. Ouvrez ensuite l'adresse locale annoncée par Streamlit, indexez le PDF et posez une question.
Les premiers démarrages téléchargent les modèles d'embeddings depuis Hugging Face; l'indexation des figures télécharge aussi les modèles CLIP configurés.


## Configuration

Les paramètres sont définis dans `.env` (ne pas y placer de secrets destinés à être partagés). Les paramètres disponibles sont documentés dans `.env.example`.

- `OLLAMA_LLM_MODEL` : modèle de réponse textuelle.
- `OLLAMA_VISION_MODEL` : modèle vision-langage utilisé pour décrire les figures et analyser les photos.
- `MODEL_TIMEOUT_SECONDS` : délai maximal des appels Ollama (650 secondes par défaut).
- `RERANKER_MODEL` : modèle cross-encoder de reclassement des passages (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` par défaut). La valeur peut aussi être un dossier local (chemin relatif à la racine du projet, par exemple `models/reranker-mmarco`). Laisser la valeur vide désactive le reranker. Le reranker reclasse les candidats (quatre fois `RETRIEVAL_TOP_K`) dans l'application Streamlit et dans l'outil MCP `rechercher_documents` ; un score plus élevé indique un passage plus pertinent.
- `VISION_TIMEOUT_SECONDS` : délai maximal de l'analyse visuelle en conversation (30 secondes par défaut). En cas de dépassement, l'application tente une réponse de repli fondée uniquement sur les sources documentaires récupérées.
- `EMBED_MODEL` et `EMBED_DIM` : modèle et dimension des embeddings textuels; ils doivent correspondre à la table PGVector textuelle.
- `CLIP_IMAGE_MODEL`, `CLIP_TEXT_MODEL`, `CLIP_EMBED_DIM` et `PGVECTOR_CLIP_TABLE` : encodeur image, encodeur texte multilingue aligné, dimension et table PGVector dédiés à la recherche visuelle.
- `ENABLE_OCR=true` : tente l'OCR local pour les pages sans texte; Tesseract et les langues configurées dans `OCR_LANGUAGE` doivent être installés.
- `MAX_PDF_SIZE_MB`, `MAX_PDF_PAGES`, `MAX_IMAGES_PER_PDF`, `MAX_PHOTO_PIXELS`, `MAX_VISION_IMAGES`, `MAX_SOURCE_IMAGE_SIZE_MB`, `MODEL_TIMEOUT_SECONDS` et `RETRIEVAL_TOP_K` : limites configurables du prototype.
- `TICKET_APPROVAL_SECRET` : secret aléatoire d'au moins 32 caractères, partagé uniquement entre l'agent et le serveur MCP. Il signe une approbation temporaire liée aux champs exacts du ticket et à l'identifiant déclaré de l'approbateur. Générer une valeur avec `python -c "import secrets; print(secrets.token_urlsafe(32))"` et la placer dans `.env` avant de lancer les deux processus. Sans ce secret, aucune création de ticket n'est possible.

Les questions qui citent une figure ou un tableau sans demander une inspection visuelle détaillée utilisent les descriptions indexées et le modèle texte. Pour une analyse visuelle explicite, l'application transmet une seule image source par défaut (`MAX_VISION_IMAGES=1`). Après toute modification de `.env`, redémarrez Streamlit.

Les identifiants PostgreSQL par défaut du Compose sont réservés au développement local. Ne pas les utiliser tels quels pour un déploiement partagé.

Si votre fichier `.env` existait déjà, mettez `EMBED_MODEL` à `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` et `PGVECTOR_TABLE` à `maintidoc_documents_multilingual`, puis réindexez les PDF. Le modèle précédent doit rester dans son ancienne table : ne mélangez pas des vecteurs produits par deux modèles.

## Fine-tuning LoRA pour la classification de tâches

Le script `finetune_classification.py` adapte `Qwen/Qwen2.5-1.5B-Instruct` à la classification de tâches de maintenance : à partir d'une description en texte libre, le modèle produit un JSON avec trois champs `category` (`plomberie`, `electricite`, `climatisation`, `mecanique`, `securite`, `informatique`), `priorite` (`basse`, `moyenne`, `haute`, `critique`) et `bloquant` (`true`/`false`).

Jeux de données : `train.jsonl` pour l'entraînement, `validation.jsonl` pour le suivi et le choix du meilleur checkpoint, et `test.jsonl` pour l'évaluation finale (245 / 53 / 53 exemples). Chaque ligne est au format questions/réponses `{"scenario": "...", "messages": [system, user, assistant]}`. Quatre scénarios de base : `classification` (JSON `category`, `priorite`, `bloquant`), `manuel` (procédure étape par étape avec consigne de sécurité), `ticket` (proposition de ticket à confirmer) et `refus` (refus d'une action dangereuse). Le générateur `scripts/generate_task_dataset.py` permet de les reconstruire.

```powershell
.\\.venv\\Scripts\\python.exe scripts/generate_task_dataset.py
.\\.venv\\Scripts\\python.exe finetune_classification.py
```

Le script enchaîne :

1. Évaluation du modèle de base sur `validation.jsonl` : taux de réussite par scénario, JSON valide, exactitude de classification par champ, tickets exacts, format des procédures et refus corrects.
2. Entraînement SFT d'un adaptateur LoRA (`r=8`, `alpha=16`) avec TRL `SFTTrainer` et `SFTConfig` sur `train.jsonl`, avec quantification 4 bits NF4 (QLoRA). Une évaluation a lieu à chaque époque (`eval_strategy="epoch"`), les checkpoints sont enregistrés dans `models/lora_checkpoints/` et le meilleur checkpoint (plus faible validation loss) est rechargé automatiquement. L'adaptateur final est enregistré dans `models/lora_adapter/`.
3. Suivi de l'apprentissage : l'historique (training loss, validation loss, learning rate, gradient norm) est écrit dans `outputs/training_history.json`, les courbes dans `outputs/courbes_apprentissage.png`, et une alerte de surapprentissage est ajoutée si la validation loss remonte après son minimum.
4. Rechargement de l'adaptateur avec le modèle de base, puis évaluation sur `validation.jsonl` et sur `test.jsonl` avec les mêmes critères (`outputs/test_eval.json`).
5. Fusion de l'adaptateur avec le modèle de base et sauvegarde du modèle fusionné dans `models/qwen2.5-1.5b-instruct-lora-merged/`.
6. Comparaison des résultats, enregistrée dans `outputs/finetuning_results.json` (bloc `training` pour les courbes et le surapprentissage, bloc `test` pour l'évaluation finale).

Options utiles : `--scenarios classification,manuel --max-train-samples 96 --epochs 2 --batch-size 4 --gradient-accumulation-steps 2 --eval-batch-size 8` pour réduire la durée sur un ordinateur portable sans GPU. Sans `--scenarios`, tous les scénarios sont utilisés. Sans `--max-train-samples`, tous les exemples de `train.jsonl` sont utilisés. `--checkpoint-dir`, `--history-file`, `--curves-file` et `--test-file` permettent de changer les chemins de sortie.

Résultats observés lors du premier entraînement (ancien jeu classification seule, 55 exemples de validation, 64 exemples d'entraînement, 2 époques, CPU sans GPU) :

| Métrique | Modèle de base | Modèle + LoRA | Écart |
| --- | --- | --- | --- |
| JSON valide | 0,291 | 1,000 | +0,709 |
| Exactitude complète | 0,091 | 0,291 | +0,200 |
| Exactitude category | 0,182 | 0,691 | +0,509 |
| Exactitude priorite | 0,109 | 0,400 | +0,291 |
| Exactitude bloquant | 0,218 | 0,800 | +0,582 |

Ces chiffres proviennent d'un entraînement court sur CPU. Pour de meilleurs résultats, utiliser plus d'exemples, plus d'époques et un GPU.

Pour utiliser le modèle fusionné dans Ollama, convertir le dossier `models/qwen2.5-1.5b-instruct-lora-merged/` en GGUF (par exemple avec `llama.cpp`), puis créer un Modelfile pointant vers ce fichier GGUF.

## Ateliers de fine-tuning — Parties 1 et 2

- `fine_tuning/partie1/partie1_concepts_fine_tuning.ipynb` : rappel des concepts fondamentaux (pré-entraînement continu, SFT, RLHF/PPO, DPO, full fine-tuning, PEFT/LoRA, matrices A et B, gel des poids, quantification 4 bits NF4, réduction de la mémoire), avec des démonstrations exécutables sur CPU et le lien avec le QLoRA de MaintiDoc.
- `fine_tuning/partie2/partie2_finetuning_multimodal_factures.ipynb` : fine-tuning multimodal de `Qwen/Qwen2.5-VL-3B-Instruct` pour extraire des factures en JSON (jeu de données synthétique, prompts image/prompt/completion, LoRA sur `q_proj` et `v_proj`, `SFTConfig`/`SFTTrainer`, courbes, meilleur checkpoint, surapprentissage, évaluation avant/après, nouvelles factures). Détails et limites dans `fine_tuning/partie2/README.md`.

## Ateliers de fine-tuning — Parties 3 et 4

- `fine_tuning/partie3/distillation.py` et `partie3_distillation.ipynb` : distillation de connaissances professeur → élève, avec les trois types (réponses, distributions, représentations) et le tableau comparatif des techniques (full fine-tuning, LoRA/PEFT, QLoRA, quantification, distillation). Démonstration réelle sur CPU avec un couple réduit `Qwen/Qwen2.5-1.5B-Instruct` → `Qwen/Qwen2.5-0.5B-Instruct`, 4 exemples d'entraînement, 2 d'évaluation, 4 pas par méthode, sortie dans `outputs/partie3_distillation.json` (ignoré par Git). Résultats observés sur la perplexité d'évaluation (élève avant → après) : réponses 4,11 → 4,01 ; distributions 4,11 → 4,21 (accord top-1 avec le professeur 91,4 % avant et après) ; représentations 4,11 → 4,03 avec cosinus des représentations 0,004 → 0,303. Démonstration très courte : ces chiffres illustrent le mécanisme, pas une performance de production.
- `fine_tuning/partie4/partie4_notebook_pedagogique.ipynb` et `partie4_notebook_epure.ipynb` : intégration du modèle multimodal dans l'architecture agentique (extraction de facture, RAG documentaire, diagnostic d'une photo d'équipement, classification, outils MCP).
- `multimodal_extraction.py` : extraction de facture en JSON validé, métriques de la Partie 2 et diagnostic d'image. Utilisé par les notebooks et le serveur MCP.
- `fine_tuning/partie2/eval_base_ollama.py` : évaluation « Avant fine-tuning » du modèle vision de base via Ollama (sans entraînement), écrite dans `outputs/partie2_base_eval.json`. L'évaluation « Après fine-tuning » exige l'exécution du notebook de la Partie 2 sur GPU.

## Serveur MCP et agent

Le serveur `mcp_server.py` expose les outils MaintiDoc via FastMCP en transport streamable HTTP (`http://127.0.0.1:23000/mcp`) :

- `rechercher_documents` : recherche des passages dans les manuels indexés (lecture seule).
- `classer_demande` : classe une demande (catégorie, priorité, bloquant) avec le modèle Ollama configuré par `OLLAMA_CLASSIFIER_MODEL`.
- `creer_ticket` : enregistre un ticket dans SQLite (`TICKETS_DB_PATH`, par défaut `data/maintidoc_tickets.db`).
- `lister_tickets` : liste les tickets enregistrés.
- `consulter_ticket` : consulte un ticket par son identifiant (lecture seule).
- `get_equipment_history(equipment_id)` et `get_open_tickets(equipment_id)` : consultent les événements et tickets MaintiDoc d'un équipement.
- `extraire_facture` : extrait en JSON validé les champs d'une facture image située dans le dossier du projet (lecture seule).

L'agent `agent_mcp.py` se connecte au serveur comme client MCP et l'orchestre avec LangGraph :

- garde-fou déterministe avant le LLM : les demandes dangereuses (travail sous tension, désactivation d'une alarme, mot de passe, pilotage à distance, etc.) sont refusées directement, et les clés d'API ou secrets sont bloqués ;
- masquage des données personnelles (e-mail, téléphone, carte bancaire) avant l'envoi au LLM ;
- nœud ReAct avec les outils MCP ;
- approbation humaine (interruption LangGraph) avant l'exécution de `creer_ticket` : l'agent demande `o/n`, puis un identifiant d'approbateur. Le serveur vérifie un jeton signé et temporaire, lié au contenu exact et à cet identifiant; un rejeu du même jeton ne crée pas de doublon.

L'identifiant saisi dans le client CLI est déclaratif : le prototype ne dispose pas encore d'authentification d'utilisateurs. Le secret d'approbation protège l'outil contre les appels MCP directs sans preuve et contre la modification/relecture d'une approbation, mais ne remplace pas une identité applicative authentifiée ni des contrôles d'accès par équipement.

```powershell
.\\.venv\\Scripts\\python.exe mcp_server.py
.\\.venv\\Scripts\\python.exe agent_mcp.py "Comment vérifier un extincteur ?"
.\\.venv\\Scripts\\python.exe agent_mcp.py
```

Le serveur MCP a besoin de PostgreSQL (index documentaire) pour `rechercher_documents` et d'Ollama pour `classer_demande`. `creer_ticket`, `lister_tickets`, `consulter_ticket`, `get_equipment_history` et `get_open_tickets` fonctionnent sans base PostgreSQL. L'historique est simulé à partir des tickets créés localement; aucune GMAO externe n'est connectée.

## API et bot Telegram

L'API FastAPI expose les réponses sourcées, l'analyse de photos, l'historique local par équipement, les tickets ouverts et le workflow de brouillon/approbation/annulation. Toutes les routes métier exigent un jeton `Bearer`; les identités et permissions sont configurées dans `MAINTIDOC_API_KEYS` au format JSON. Un compte comporte un `subject`, une liste `roles` (`documents:read`, `equipment:read`, `tickets:read`, `tickets:write`, `tickets:approve`) et une liste `equipment_ids`. Le rôle `admin` donne accès à tous les équipements.

Générez des jetons aléatoires d'au moins 32 caractères avec `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Déclarez un jeton distinct par identité dans `MAINTIDOC_API_KEYS`; n'accordez `documents:read` qu'aux utilisateurs autorisés à interroger l'ensemble du corpus partagé. Les documents ne sont pas encore filtrés par ACL individuelles.

Pour démarrer l'API et PostgreSQL sous Docker Compose, configurez `.env` à partir de `.env.example`, remplacez les valeurs d'exemple et définissez `TICKET_APPROVAL_SECRET`, puis lancez :

```powershell
docker compose up --build -d api
```

L'API répond sur `http://localhost:8000`; `/health` est public pour le healthcheck et `/docs` décrit les contrats HTTP. Le conteneur API utilise Ollama sur l'hôte (`host.docker.internal:11434`); Ollama et les modèles configurés doivent donc être installés et démarrés sur Windows.

Pour le bot, créez-le avec BotFather et configurez `TELEGRAM_BOT_TOKEN`. `TELEGRAM_USER_TOKENS` associe chaque identifiant numérique Telegram autorisé au jeton API de son identité, par exemple `'{"123456789":"<jeton-api>"}'`. Le jeton du bot et les jetons API sont des secrets : gardez-les dans `.env`, ne les envoyez pas dans cette conversation et ne les versionnez pas. Puis lancez :

```powershell
docker compose --profile telegram up --build -d
```

Commandes disponibles : `/ask`, photo avec légende `/analyze`, `/history ID`, `/tickets ID`, `/create_ticket ID | categorie | priorite | oui/non | titre | description`, `/approve ID_BROUILLON` et `/cancel ID_BROUILLON`. Un brouillon affiche son contenu avant approbation; seul un compte qui a le rôle et l'accès équipement requis peut l'approuver. Les analyses peuvent prendre jusqu'au timeout du modèle local.

## Adaptation et évaluation du reranker

Le dépôt fournit un générateur de candidats, mais pas de jugements de pertinence vérifiés. Pour créer `data/reranker_seed_candidates.jsonl` à partir des PDF de `data/`, lancez :

```powershell
.\.venv\Scripts\python.exe scripts/generate_reranker_candidates.py --pairs 800
```

Le générateur déduplique les PDF, extrait des passages, construit des questions par mots-clés et propose un passage positif et un négatif d'un autre document. Chaque ligne porte `verified: false` : ce sont des labels heuristiques, pas des exemples validés. Un technicien doit contrôler le passage, la question et le label, corriger `relevance` si nécessaire puis mettre `verified` à `true`. Ne marquez pas automatiquement toutes les lignes comme vérifiées. Le fichier d'entraînement contient une paire par ligne avec `query`, `passage`, `relevance` binaire (`1` pertinent, `0` non pertinent) et `verified: true`. N'utilisez pas les jeux de classification de tickets comme labels de pertinence.

```json
{"query":"Comment contrôler la pompe ?","passage":"Vérifier l'alimentation avant toute intervention.","relevance":1,"verified":true}
```

Après constitution d'au moins 800 paires vérifiées, adaptez et versionnez un CrossEncoder dans un nouveau dossier :

```powershell
.\.venv\Scripts\python.exe scripts/finetune_reranker.py --train data/reranker_train.jsonl --output models/reranker-maintidoc-v1 --base-model cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 --epochs 3
```

Le jeu d'évaluation est un JSONL groupé par requête, avec une liste de passages candidats préalablement récupérés et leur pertinence graduée (0 à 3). Utilisez le même jeu pour chaque configuration :

```json
{"query":"Comment contrôler la pompe ?","results":[{"text":"Passage A...","relevance":3},{"text":"Passage B...","relevance":0}]}
```

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_reranker.py data/reranker_eval.jsonl --model none --model cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 --model models/reranker-maintidoc-v1 --output outputs/reranker_comparison.json
```

Le rapport observe nDCG@5 et MRR@10; il ne constitue pas une garantie de performance. Pour activer le modèle adapté dans l'application, définissez `RERANKER_MODEL=models/reranker-maintidoc-v1` dans `.env` et redémarrez les processus.

## Livrables par étape

La matrice ci-dessous distingue les livrables présents dans le dépôt, ceux qui restent incomplets et ceux qui ne sont pas à 100 % vérifiables sur les données disponibles.

### Étape 1 — Socle documentaire et RAG textuel

| Référence | Livrable | État dans le projet |
| --- | --- | --- |
| L1.1 | Note de cadrage et architecture | Réalisé : le README présente l'objectif, les composants, les limites et l'architecture du système dans `docs/maintidoc_architecture.png`. |
| L1.2 | Pipeline d'ingestion documentaire | Réalisé : extraction PDF, découpage, métadonnées et OCR facultatif via `maintidoc_rag.py` et `scripts/index_pdf.py`. |
| L1.3 | Index Qdrant et métadonnées | Adapté localement : PGVector est utilisé; les métadonnées sont conservées, mais Qdrant n'est pas le moteur livré. |
| L1.4 | API FastAPI et chaîne RAG | Réalisé pour la chaîne RAG et l'API FastAPI documentaire; PGVector remplace Qdrant. |
| L1.5 | Interface Streamlit minimale | Réalisé : l'application principale `app.py` permet le chargement, l'indexation, les questions et les photos. |
| L1.6 | Rapport de tests documentaires et d'accès | Réalisé partiellement : les tests unitaires existent, mais le rapport complet de validation sur 30 à 50 documents autorisés reste à produire. |

### Étape 2 — IA multimodale et fine-tuning

| Référence | Livrable | État dans le projet |
| --- | --- | --- |
| L2.1 | Module d'analyse d'images avec VLM | Réalisé : modèle vision Ollama, analyse photo, fallback documentaire et timeout dédiés. |
| L2.2 | Pipeline RAG multimodal | Réalisé : recherche textuelle, CLIP image/texte, fusion RRF et sources multimodales. |
| L2.3 | Jeu de données d'adaptation | Partiel : `data/reranker_seed_candidates.jsonl` contient 800 candidats non vérifiés; les annotations expertes ne sont pas présentes. |
| L2.4 | Reranker adapté et versionné | Non réalisé : les scripts existent, mais aucun modèle fine-tuné vérifié n'est enregistré dans `models/`. |
| L2.5 | Rapport comparatif des métriques | Non réalisé : `nDCG@5` et `MRR@10` sont calculables, mais aucun jeu d'évaluation ni rapport comparé complet n'est disponible. |
| L2.6 | Application V2 texte + photographie | Réalisé dans l'application principale Streamlit et via l'API `/api/v1/analyze`. |

### Étape 3 — Orchestration agentique et MCP

| Référence | Livrable | État dans le projet |
| --- | --- | --- |
| L3.1 | Workflow LangGraph documenté | Réalisé : graphe ReAct, garde-fous, interruption d'approbation et README. |
| L3.2 | Serveur MCP de démonstration | Réalisé : `mcp_server.py` expose recherche, classification, tickets, historique, factures et images. |
| L3.3 | Client MCP intégré | Réalisé : `agent_mcp.py` charge les outils MCP et les orchestre avec LangGraph. |
| L3.4 | Génération de brouillons de tickets | Réalisé : brouillons API et proposition CLI avec contenu exact à approuver. |
| L3.5 | Validation humaine et contrôles d'accès | Réalisé pour les contrôles locaux : interruption, jeton lié au contenu, approbateur, idempotence et rôles Bearer. L'identité reste locale, pas fédérée. |
| L3.6 | Démonstration de bout en bout | Réalisé localement pour les tickets, historique simulé, Streamlit et Telegram; pas de GMAO externe réelle. |

### Étape 4 — Client Web, Telegram/Discord, sécurité et déploiement

| Référence | Livrable | État dans le projet |
| --- | --- | --- |
| L4.1 | Bot Telegram ou Discord opérationnel | Réalisé pour Telegram : `/ask`, `/analyze`, historique, tickets, approbation et annulation sont implémentés et testés par commande. |
| L4.2 | Backend intégré avec gestion des identités | Réalisé partiellement : FastAPI Bearer, rôles et équipements sont présents; les identités sont des jetons JSON locaux, pas un fournisseur d'identité externe. |
| L4.3 | Docker Compose et guide d'installation | Réalisé : PostgreSQL/PGVector, API et profil Telegram sont composés; Ollama reste installé sur l'hôte Windows. |
| L4.4 | Tests automatisés et scénarios de sécurité | Réalisé partiellement : 53 tests locaux couvrent RAG, citations, API, MCP, tickets et garde-fous; la suite n'évalue pas 150 scénarios complets. |
| L4.5 | Rapport d'évaluation et performances | Non réalisé : aucune campagne documentée sur environ 150 scénarios, latence, citations, sécurité et ressources. |
| L4.6 | Documentation utilisateur et technique | Réalisé : README, `.env.example`, Docker, procédures, captures, vidéo et scripts sont documentés. |
| L4.7 | Démonstration et soutenance finale | Réalisé partiellement : démonstration locale, captures et vidéo disponibles; soutenance orales/équipements réels hors dépôt. |

## Limites par rapport à la spécification cible

L'API et le bot sont maintenant intégrés, mais l'ensemble reste un prototype local, pas un système de production. L'index documentaire reste sur PGVector et les fichiers restent locaux plutôt que Qdrant/MinIO. Le contrôle d'accès documentaire est global au corpus, pas filtré par ACL de document. L'historique de démonstration provient uniquement des tickets MaintiDoc; il n'interroge pas une GMAO réelle. Le MCP local n'est pas un service distant authentifié et ne doit pas être exposé à Internet.

Le reranker pré-entraîné est utilisé, mais aucun reranker n'a été fine-tuné : le script attend 800 à 1 500 paires requête/passage avec pertinence vérifiée. Les jeux `train.jsonl`, `validation.jsonl` et `test.jsonl` portent sur des tâches de maintenance et ne sont pas des jugements de pertinence. Le rapport comparatif nDCG@5/MRR@10 et l'évaluation d'environ 150 scénarios de sécurité/qualité restent à produire sur des données validées; aucun résultat n'est inventé ici. MLflow n'est pas configuré. Streamlit reste une interface locale mono-utilisateur et n'est pas encore derrière l'authentification de l'API.

Les descriptions visuelles sont produites par un modèle et doivent être vérifiées sur le PDF original. L'OCR est désactivé par défaut. Les documents ne doivent pas contenir de données personnelles ou confidentielles dans cette démonstration locale.

## Vérification

Exécuter les tests ciblés :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Démonstration vidéo

Une démonstration silencieuse de 24 secondes présente Streamlit et Telegram, avec les captures des scénarios `/ask`, analyse de figure et réponse prudente.

[![Démonstration MaintiDoc](docs/captures/demo_streamlit_figure_wait.png)](docs/demo_maintidoc.mp4)

▶ [Lire ou télécharger la vidéo de démonstration](docs/demo_maintidoc.mp4)

### Évaluation manuelle des réponses et des sources

Les tests automatisés vérifient le comportement du code, mais ne mesurent pas la
qualité des réponses générées par les modèles locaux. Pour documenter cette
qualité, indexez le même PDF avant chaque série d'essais et consignez les
résultats observés ci-dessous. Ne supposez pas qu'une réponse est correcte
uniquement parce qu'elle contient une citation : comparez-la à la page citée.

Pour les essais avec image, joignez une image extraite ou recadrée d'une figure
du PDF indexé. Gardez cette image identique lorsque vous comparez plusieurs
configurations. Les références affichées par l'application doivent indiquer le
document et la page; la photo jointe est une observation utilisateur et ne
constitue pas une source documentaire.

| Scénario | Question / entrée | Résultat à vérifier |
| --- | --- | --- |
| Recherche textuelle | Posez une question factuelle dont la réponse apparaît explicitement dans le texte du PDF. | Réponse conforme au passage; citation du bon document et de la bonne page. |
| Reformulation | Reposez la même question avec des mots différents, sans reprendre la phrase du PDF. | La source pertinente est retrouvée et la réponse reste fidèle au document. |
| Figure demandée | Demandez ce qu'illustre une figure ou sur quelle page elle se trouve. | La réponse cite la page de la figure; la figure est visible dans les sources si elle a été retrouvée. |
| Recherche par image | Joignez une figure du PDF et demandez où elle apparaît ou ce qu'elle représente dans le document. | La recherche retrouve la figure correspondante et cite sa page; vérifiez que l'image affichée correspond bien. |
| Analyse d'une image | Joignez une photo/figure et demandez une description visuelle ou une comparaison avec le manuel. | La réponse distingue l'observation de l'image des informations documentaires et cite le manuel pour toute affirmation qui en vient. |
| Information absente | Posez une question dont la réponse ne figure pas dans le PDF. | L'assistant indique que les sources disponibles ne permettent pas de répondre, plutôt que d'inventer une réponse; vérifiez les sources proposées. |
| Figure non décrite à l'indexation | Si l'indexation affiche « Image extraite..., mais non indexée: timed out », testez une question qui dépend de cette figure. | Notez si la figure a malgré tout été retrouvée par CLIP. Un délai dépassé pour sa description ne garantit pas son indexation textuelle; vérifiez aussi le bilan d'indexation et les sources retournées. |

#### Résultats observés

Complétez une ligne par essai. Notez le nom du PDF, les modèles utilisés et
les paramètres pertinents (`MODEL_TIMEOUT_SECONDS`, `MAX_VISION_IMAGES`),
afin de pouvoir comparer les essais. Ajoutez une capture d'écran si utile,
en veillant à ne pas inclure de données confidentielles.

| Date | Scénario | PDF / modèles | Réponse correcte ? | Source attendue → source citée (page/type) | Notes / capture |
| --- | --- | --- | --- | --- | --- |
| 2026-12-06 | Recherche textuelle — « Pourquoi le Transformer peut-il traiter les séquences sans récurrence, et quel mécanisme utilise-t-il à la place ? » | `attentionisallyouneed.pdf`; modèles/configuration non notés | Partiellement : l'attention est correctement identifiée, mais certains détails sur l'enchaînement des couches sont mélangés. | Attendu : passage expliquant la parallélisation et l'attention; sources visibles p. 2 (texte), p. 3 et p. 4 (figures). | L'interface annonce 4 sources; les captures permettent d'en identifier 3. |
| 2026-12-06 | Question textuelle — « À quoi servent les encodages positionnels dans le Transformer ? » | `attentionisallyouneed.pdf`; modèles/configuration non notés | Partiellement : l'explication initiale sur l'ajout d'information de position est pertinente, mais la réponse dérive ensuite vers des détails de la table 3 sur `dk` et les variantes d'encodage. | Source citée : p. 9 (texte, table 3) et p. 4 (figure d'attention multi-têtes). La p. 9 apporte un contexte sur les variantes d'encodage, mais ne justifie pas à elle seule toute l'explication; la figure p. 4 est peu pertinente pour la question. | 3 sources affichées dans l'interface; vérifier la réponse contre le passage du PDF sur les encodages positionnels. |
| 2026-12-06 | Figure avec image jointe — « Expliquez cette figure » | `attentionisallyouneed.pdf`; modèles/configuration non visibles sur les captures | Partiellement : la réponse décrit les piles encodeur/décodeur et leurs sous-couches, mais la formulation de la sous-couche feed-forward est imprécise. | Essai local : texte des p. 2–3 et figure p. 3; vérifier que l'interface cite bien les deux pages. | Deux captures : l'image jointe puis la réponse; les références et l'avertissement éventuel ne sont pas visibles dans la capture de la réponse. |
| 2027-01-01 | `/ask` — « Bonjour, peux-tu confirmer que tu es MaintiDoc ? » | Telegram, PDF `attentionisallyouneed.pdf`/`d87d482d5ae7960e2e43`; modèle texte local | Correct sur le fond : la réponse refuse d'inventer une preuve d'identité et indique que les preuves documentaires ne sont pas disponibles dans les données fournies. | Sources affichées : document PDF, avec complétion automatique des références; aucune capture d'image n'a été jointe à cette question. | La formulation « détails précis... pas clairement lisibles dans les images fournies » était une fuite de contexte visuel devenue hors sujet. Ce comportement doit être corrigé pour `/ask` sans image; le message de travail précédent « Recherche documentaire en cours » apparaît normalement avant la réponse. |
| 2027-01-01 | `/ask` — « Quelle est la différence entre un modèle séquence-récurrence et l'attention ? » | Telegram, `attentionisallyouneed.pdf` et version indexée `d87d482d5ae7960e2e43_attentionisallyouneed.pdf`; modèle texte local | Réponse pertinente : elle distingue traitement séquentiel factorisé selon les positions, dépendances cachées et avantage de parallélisation de l'attention. | Une source est visible comme `[e7e825cf-8d7e-5cf6-ba96-cedec7ca785d]`, plus deux autres références du PDF; une page est affichée comme `p. ?`, à vérifier contre le PDF. | Le bot explique que les références ont été complétées automatiquement; la citation avec une page inconnue doit être corrigée avant de la considérer comme vérifiée. |

<details>
<summary>Captures de l'essai 1 — question textuelle</summary>

![Question et réponse avec les premières sources](docs/captures/Screenshot%202026-12-06%20160632.png)

![Sources retrouvées et figure de la page 4](docs/captures/Screenshot%202026-12-06%20161023.png)

![Détail de la figure de la page 4](docs/captures/Screenshot%202026-12-06%20161040.png)

![Figure de la page 3 dans les sources](docs/captures/Screenshot%202026-12-06%20161050.png)

![Description et sources de la page 3](docs/captures/Screenshot%202026-12-06%20161124.png)

![Détail de l'architecture Transformer](docs/captures/Screenshot%202026-12-06%20161133.png)

![Bas de la figure de la page 3](docs/captures/Screenshot%202026-12-06%20161141.png)

</details>

<details>
<summary>Captures de l'essai 2 — encodages positionnels</summary>

![Question, réponse et sources de l'essai 2](docs/captures/Screenshot%202026-12-06%20162813.png)

![Figure de la page 4 affichée dans les sources](docs/captures/Screenshot%202026-12-06%20162900.png)

![Détail de la figure de la page 4](docs/captures/Screenshot%202026-12-06%20162918.png)

</details>


<details>
<summary>Captures de l'essai 3 — « Expliquez cette figure »</summary>

![Figure de la page 3 jointe à la question](docs/captures/Screenshot%202026-12-06%20225948.png)

![Réponse générée pour la figure du Transformer](docs/captures/Screenshot%202026-12-06%20230001.png)

</details>

<details>
<summary>Captures Telegram — vérification d'identité</summary>

![Attente documentaire puis réponse prudente sur l'identité MaintiDoc](docs/captures/telegram_2027-01-01_maintidoc_identity.png)

</details>

<details>
<summary>Captures Telegram — séquence-récurrence versus attention</summary>

![Question, attente documentaire et explication comparative](docs/captures/telegram_2027-01-01_recurrence_attention.png)

</details>