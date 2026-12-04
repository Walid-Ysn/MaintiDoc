# MaintiDoc — prototype RAG documentaire multimodal

MaintiDoc est un prototype pédagogique qui indexe des manuels PDF dans PostgreSQL/PGVector et permet de les interroger dans une interface conversationnelle Streamlit. Le prototype extrait le texte et les tableaux, demande à un modèle vision local de décrire les figures, puis affiche les références récupérées sous chaque réponse. Une photo peut aussi être jointe à une question.

MaintiDoc est une aide documentaire expérimentale. Il ne pilote aucun équipement, ne garantit pas un diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.

## Fonctions implémentées

- Chargement de plusieurs PDF et indexation de leur texte, tableaux détectés et figures.
- Descriptions de figures générées par Ollama et indexées avec le texte pour permettre leur recherche.
- Embeddings CLIP image et texte multilingue dans une table PGVector séparée, avec fusion des résultats textuels et visuels par Reciprocal Rank Fusion.
- Embeddings textuels locaux multilingues (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` par défaut) et stockage PGVector.
- Interface de chat avec historique de conversation et ajout d'une photo.
- Workflow borné LangGraph : analyse visuelle facultative, recherche documentaire, transmission des figures retenues au modèle vision, génération JSON validée par Pydantic et rejet des identifiants de citation absents des résultats.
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
- `EMBED_MODEL` et `EMBED_DIM` : modèle et dimension des embeddings textuels; ils doivent correspondre à la table PGVector textuelle.
- `CLIP_IMAGE_MODEL`, `CLIP_TEXT_MODEL`, `CLIP_EMBED_DIM` et `PGVECTOR_CLIP_TABLE` : encodeur image, encodeur texte multilingue aligné, dimension et table PGVector dédiés à la recherche visuelle.
- `ENABLE_OCR=true` : tente l'OCR local pour les pages sans texte; Tesseract et les langues configurées dans `OCR_LANGUAGE` doivent être installés.
- `MAX_PDF_SIZE_MB`, `MAX_PDF_PAGES`, `MAX_IMAGES_PER_PDF`, `MAX_PHOTO_PIXELS`, `MAX_VISION_IMAGES`, `MAX_SOURCE_IMAGE_SIZE_MB`, `MODEL_TIMEOUT_SECONDS` et `RETRIEVAL_TOP_K` : limites configurables du prototype.

Les identifiants PostgreSQL par défaut du Compose sont réservés au développement local. Ne pas les utiliser tels quels pour un déploiement partagé.

Si votre fichier `.env` existait déjà, mettez `EMBED_MODEL` à `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` et `PGVECTOR_TABLE` à `maintidoc_documents_multilingual`, puis réindexez les PDF. Le modèle précédent doit rester dans son ancienne table : ne mélangez pas des vecteurs produits par deux modèles.

## Limites par rapport à la spécification cible

Cette version améliore le prototype local; elle ne constitue pas le système de production décrit dans la spécification complète. Elle utilise Streamlit + PGVector, pas FastAPI + Qdrant + MinIO. Elle n'inclut pas encore l'authentification multi-utilisateur, le filtrage par groupes, un serveur MCP, la consultation de tickets, la création de tickets avec approbation humaine, un reranker fine-tuné, MLflow, ni le jeu de tests d'évaluation et de sécurité. Le graphe LangGraph est limité au flux de recherche et de réponse; il n'autorise aucune action externe.

Les descriptions visuelles sont produites par un modèle et doivent être vérifiées sur le PDF original. L'OCR est désactivé par défaut. Les documents ne doivent pas contenir de données personnelles ou confidentielles dans cette démonstration locale.

## Vérification

Exécuter les tests ciblés :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
