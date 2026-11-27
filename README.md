# MaintiDoc — prototype documentaire

Prototype pédagogique basé sur le PDF *Attention Is All You Need*. Il indexe le texte dans PostgreSQL/PGVector, génère les embeddings localement avec Sentence Transformers, interroge un modèle Ollama et propose un mode agentique avec outil LangChain. Il n'agit pas sur les équipements et ne crée aucun ticket.

## Prérequis

- Python 3.11 (les versions plus récentes non encore prises en charge par les dépendances, comme Python 3.15, peuvent échouer à l'installation)
- Docker avec Docker Compose, pour PostgreSQL + l'extension pgvector
- Ollama installé et lancé localement
- Mémoire et espace disque suffisants pour télécharger le modèle d'embeddings et le LLM

## Démarrage (Linux/macOS/WSL)

```bash
cd MaintiDoc
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d
ollama pull qwen2.5:3b
ollama serve  # dans un autre terminal si le service n'est pas déjà actif
streamlit run app.py
```

Ouvrir l'URL locale annoncée par Streamlit. Cliquer sur **Indexer le PDF recommandé**, attendre le téléchargement initial du modèle d'embeddings, puis poser une question. La première indexation peut être lente.

### Windows

Dans PowerShell, créer l'environnement avec Python 3.11, installer les dépendances puis lancer Streamlit avec ce même interpréteur. Cela évite de démarrer l'application avec un Python différent de celui où SQLAlchemy et les autres dépendances sont installés.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Docker Desktop doit être démarré; Ollama doit être accessible sur `http://localhost:11434`.

## Architecture et décisions

- `PyMuPDFReader` (LlamaIndex) lit les pages et conserve les métadonnées; les passages extraits sont indexés avec le numéro de page.
- `BAAI/bge-small-en-v1.5` produit des vecteurs de 384 dimensions; `PGVectorStore` les stocke dans PostgreSQL.
- PyMuPDF extrait aussi les images intégrées et les montre dans l'interface. À ce stade, leurs légendes, descriptions automatiques, tables structurées et embeddings CLIP ne sont pas encore générés. Les images ne sont donc pas présentées comme des sources interrogeables.
- En mode agentique, LangChain expose `search_manual`; le modèle peut appeler cet outil avant de formuler sa réponse. Le mode simple utilise le retriever LlamaIndex directement.
- Le LLM ne doit pas répondre au-delà des extraits et doit citer les pages. Vérifier les références avec le PDF original.

## Limites connues / prochaines étapes

1. Ajouter suppression/remplacement propre d'un document et filtrage par `file_name` : le prototype actuel ajoute les documents à une table commune.
2. Améliorer le découpage (chunking) et prévoir des modèles multilingues pour des manuels français.
3. Ajouter extraction des tableaux (Camelot/pdfplumber) et descriptions d'images multimodales validées; indexer CLIP séparément pour la recherche visuelle.
4. Ajouter un serveur MCP simulant l'historique d'interventions, puis proposer un brouillon de ticket avec une étape explicite de validation humaine avant toute création.
5. Ajouter tests automatisés, gestion des erreurs et authentification pour une version de démonstration multi-utilisateur.

## Sécurité et usage

MaintiDoc est une aide documentaire expérimentale, pas un système de commande. Il ne pilote aucun équipement. Les recommandations doivent être contrôlées par un technicien habilité; ne pas utiliser la sortie seule pour une intervention à risque.
