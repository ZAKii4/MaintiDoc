# MaintiDoc

MaintiDoc répond aux questions d'un technicien à partir de manuels PDF : texte, tableaux et figures. Chaque réponse cite ses pages. Tout fonctionne en local, avec des modèles open source.

Projet du module du Pr. Youssfi (EMSI, 5IIR).

![Réponse à une question de procédure, avec ses sources](docs/04-procedure-sources.png)

## Installation

Prérequis : macOS, [Homebrew](https://brew.sh), [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), 16 Go de mémoire et environ 12 Go de disque libre.

```bash
git clone https://github.com/ZAKii4/MaintiDoc.git
cd MaintiDoc
```

Toutes les commandes se lancent depuis la racine du dépôt.

### 1. Dépendances Python

```bash
uv sync
```

### 2. PostgreSQL 17 et pgvector, sur le port 5433

```bash
brew install postgresql@17 pgvector
export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"
```

Le projet utilise le port 5433, pour ne pas gêner un autre PostgreSQL déjà installé sur 5432. Règle-le une fois, puis démarre le serveur :

```bash
grep -q '^port = 5433' /opt/homebrew/var/postgresql@17/postgresql.conf || echo 'port = 5433' >> /opt/homebrew/var/postgresql@17/postgresql.conf
brew services start postgresql@17
pg_isready -h localhost -p 5433
```

Crée la base (une seule fois ; ignore l'erreur « already exists ») :

```bash
createdb -h localhost -p 5433 maintidoc
psql -h localhost -p 5433 -d maintidoc -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

Pour une autre adresse, copie `.env.example` en `.env` et modifie `MAINTIDOC_DSN`.

### 3. Modèles Ollama

```bash
ollama pull qwen3:8b
ollama pull qwen2.5vl:3b
ollama pull bge-m3
```

Le reranker (environ 490 Mo) reclasse les passages trouvés. Sans lui, MaintiDoc fonctionne, avec un classement moins bon :

```bash
uv run python -m maintidoc.reranker
```

La version adaptée à nos documents n'est pas dans le dépôt. Elle se refait à partir du jeu synthétique, avec `uv run python -m evaluation.entrainer_reranker`. Voir [sa carte](models/reranker-maintidoc.md).

Le modèle CLIP (ViT-B-32) se télécharge seul à la première utilisation.

## Utilisation

### Indexer les documents

```bash
uv run python -m maintidoc.ingestion
uv run python -m maintidoc.ingestion "pdfs/attention is all you need.pdf"
```

La première commande indexe le manuel par défaut, en accès `technicien`. Compte environ 2 minutes la première fois. Pour un autre PDF, choisis le niveau avec `--access-level public`, `technicien` ou `responsable`.

### Lancer l'interface

```bash
uv run streamlit run maintidoc/app.py --server.address localhost
```

Ouvre <http://localhost:8501>. Garde `--server.address localhost` : sans cette option, Streamlit est accessible aux autres machines du réseau.

### Lancer le service de maintenance fictif

Il sert aux historiques et aux tickets. Crée d'abord `.env` avec un secret :

```bash
cp .env.example .env
python3 -c "import secrets; print('MAINTIDOC_SECRET=' + secrets.token_urlsafe(48))" >> .env
uv run python -m maintenance.serveur
```

Laisse-le tourner, puis demande dans l'interface : « Le voyant orange du GH-03 est allumé, prépare un ticket. » Rien n'est créé avant ton clic sur « Approuver ». Les données sont fictives. Voir [le rapport de l'étape 3](docs/RAPPORT_ETAPE3.md).

### Lancer l'API, le bot Telegram ou Docker

Voir [la documentation technique](docs/TECHNIQUE.md). Pour l'usage quotidien, voir [le guide d'utilisation](docs/UTILISATION.md).

### Lancer les tests

```bash
uv run python -m pytest maintidoc/tests
```

Compte environ 12 minutes : les tests utilisent la vraie base et les vrais modèles. Ils suppriment eux-mêmes les documents qu'ils créent.

## Architecture

```text
 PDF
  |
  v
 ingestion.py ----- LlamaIndex + PyMuPDF : texte, tableaux, figures
  |                        |
  |                        +--> vision.py      description des photos (qwen2.5vl:3b)
  |                        +--> embeddings.py  bge-m3 (texte, 1024) et CLIP (image, 512)
  v
 PostgreSQL 17 + pgvector (port 5433)
  documents | data_maintidoc_chunks_bge_m3 | images_clip
  ^
  | filtre SQL sur le niveau d'accès
  |
 retrieval.py ----- search_text, search_images
  ^
  |
 fusion.py -------- texte + tableaux + figures, puis reranker.py
  ^
  | 3 recherches au plus par question
  |
 agent.py --------- LangChain + qwen3:8b, mémoire par conversation
  ^
  |
 app.py ----------- Streamlit : indexation, chat, sources, figures
```

| Fichier | Rôle |
| --- | --- |
| `config.py` | Réglages, chemins, niveaux d'accès |
| `db.py` | Schéma, connexions, transaction d'indexation |
| `ingestion.py` | Du PDF à la base |
| `vision.py`, `embeddings.py` | Modèles de vision et vecteurs |
| `retrieval.py` | Recherche, sans LLM |
| `fusion.py`, `reranker.py` | Réunion des résultats par rang, puis reclassement |
| `photo.py`, `uploads.py` | Analyse d'une photo, contrôle des images reçues |
| `agent.py`, `schemas.py` | Agent, outils et sortie structurée |
| `workflow.py`, `mcp_client.py` | Graphe LangGraph avec approbation, client MCP |
| `api.py`, `bot.py` | API FastAPI et bot Telegram |
| `maintenance/` | Serveur MCP fictif, droits et jetons |
| `app.py` | Interface |
| `evaluation/` | Jeux de questions, mesures, entraînement du reranker |

## Réponse à l'énoncé

| Exigence | Réalisation |
| --- | --- |
| 1. PDF avec texte, images et tableaux | Manuel de la FAA (28 pages, 4 tableaux, 29 figures) et article (11 pages, 3 tableaux, 3 figures) |
| 2. LlamaIndex, embeddings open source, PGVector | `ingestion.py`, `bge-m3`, `PGVectorStore` |
| 3. CLIP et descriptions d'images indexées | Table `images_clip`, et descriptions indexées comme du texte |
| 4. RAG avec Qwen via Ollama | `qwen3:8b`, réponses fondées sur les passages retrouvés |
| 5. Interface Streamlit | `app.py` |
| 6. Orchestration agentique LangChain | `create_agent`, 3 outils, mémoire, 3 recherches au plus |

## Résultats

| Mesure | Résultat |
| --- | --- |
| Bon passage dans les 5 premiers, manuel | 13 questions sur 13 |
| Bon passage dans les 5 premiers, article | 16 questions sur 17 |
| Tests automatiques | 85 réussis sur 85 |
| Indexation du manuel, sans cache | de 88 à 128 s |
| Temps de réponse habituel | 15 à 25 s sur un Mac M4 de 16 Go |

Les questions sont dans `maintidoc/tests/questions_manuel.json` et `maintidoc/tests/questions.json`. Pour le manuel, une question compte seulement si la page **et** le type (texte, tableau, figure) sont bons.

## Sources des documents

- `pdfs/faa_amt_general_ch1.pdf` : chapitre 1 de l'*Aviation Maintenance Technician Handbook – General* (FAA-H-8083-30B, 2023), publié par la [Federal Aviation Administration](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation). Œuvre du gouvernement américain, dans le domaine public.
- `pdfs/attention is all you need.pdf` : Vaswani et al., NIPS 2017. Il sert aux tests de non-régression.

## Limites

- MaintiDoc aide à trouver une information. Il ne remplace ni le manuel du constructeur, ni un technicien habilité.
- Le niveau d'accès de l'utilisateur est un réglage (`MAINTIDOC_USER_LEVEL`), pas une authentification.
- Les descriptions de photos par le petit modèle de vision sont parfois fausses. La légende exacte du PDF est toujours affichée.
- Les PDF scannés, sans texte, ne sont pas pris en charge.
- La mémoire de conversation est perdue à l'arrêt de l'application, et ne garde que les derniers échanges.
- Les réponses en français traduisent un manuel en anglais : en cas de doute, lis la page citée.

## Captures

| | |
| --- | --- |
| [Accueil](docs/01-accueil.png) | [Indexation en cours](docs/02-indexation-en-cours.png) |
| [Indexation terminée](docs/03-indexation-terminee.png) | [Procédure et sources](docs/04-procedure-sources.png) |
| [Valeur d'un tableau](docs/05-valeur-tableau.png) | [Question sur une figure](docs/06-figure.png) |
| [PostgreSQL arrêté](docs/07-erreur-postgresql.png) | |

Voir aussi [l'ancienne version](docs/ANCIENNE_VERSION.md), [le rapport de la partie 1](docs/RAPPORT.md), [celui de l'étape 2](docs/RAPPORT_ETAPE2.md), [celui de l'étape 3](docs/RAPPORT_ETAPE3.md), [le scénario de démonstration](docs/DEMO.md), [les décisions](docs/DECISIONS.md) et [le plan de l'étape 2](docs/PLAN_ETAPE2.md).
