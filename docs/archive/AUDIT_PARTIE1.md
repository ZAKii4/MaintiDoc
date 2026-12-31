# AUDIT DE LA PARTIE 1 — État réel de l'existant avant la Partie 2 (`MaintiDoc`)

- **Date de l'audit** : 2026-12-10
- **Périmètre inspecté** : `~/dev/rag-mm-ag` (dossier de travail), `~/dev`, et `~/Documents/Projets (déplacés du dossier perso)/` (en lecture seule des métadonnées et empreintes).
- **Mode d'exécution** : lecture seule stricte (aucune installation, aucun service démarré, aucune modification du code ou du notebook, aucun commit).
- **Référentiels utilisés** :
  - **R1** : Énoncé de la *Première partie* (6 exigences, détaillées en 9 sous-exigences `1`, `2a`, `2b`, `2c`, `3a`, `3b`, `4`, `5`, `6` conformément à `maintidoc/SPEC.md` §1).
  - **R2** : Étape 1 et contraintes transversales de la *Feuille de route du projet* (Pr. Youssfi), reprises dans `maintidoc/TACHE_AUDIT.md` et `maintidoc/SPEC.md` §8.

---

## A. Inventaire factuel de ce qui existe

### A.1 Dépôt de travail `~/dev/rag-mm-ag`

- **Historique Git (`git log --oneline -10`)** :
  ```text
  79104b7 (HEAD -> main) Met à jour le contexte après livraison
  6a5bcbc Ajoute les tests complémentaires et la mémoire LangGraph
  97aa212 Ajoute ipywidgets et langchain aux dépendances
  dc80e01 (origin/main, origin/HEAD) Réexécution complète du notebook et nouvel export PDF
  f138402 Interprétations après chaque cellule et export PDF du notebook
  8efed36 Clarification d'une phrase du compte rendu
  4dc65c2 Ajout du compte rendu dans le notebook
  9849cd3 RAG multimodal et agentique sur « Attention Is All You Need »
  ```

- **État Git (`git status -sb` et `git diff .gitignore`)** :
  ```text
  ## main...origin/main [ahead 3]
   M .gitignore
  ?? maintidoc/
  ```
  *(Note : `.gitignore` comporte 3 lignes ajoutées non commitées : `maintidoc/data/`, `maintidoc/logs/`, `.env`.)*

- **Arborescence à 2 niveaux (hors `.venv`, `.git`, `chroma_db`, `resultats_pdf`)** :
  ```text
  .
  ./.python-version
  ./CONTEXTE_PROJET.md
  ./_backup
  ./_backup/icloud_avant_copie
  ./_backup/rag_multimodal_agentique_20261210_015519.ipynb
  ./_backup/rag_multimodal_agentique_run.ipynb
  ./maintidoc
  ./maintidoc/SPEC.md
  ./maintidoc/TACHE_AUDIT.md
  ./pdfs
  ./pdfs/attention is all you need.pdf
  ./pyproject.toml
  ./rag_multimodal_agentique.ipynb
  ./rag_multimodal_agentique.pdf
  ./uv.lock
  ```
  **Constat clé** : le dossier `maintidoc/` ne contient actuellement que les deux documents Markdown de cadrage (`SPEC.md` et `TACHE_AUDIT.md`). **Aucun fichier `.py`** (`config.py`, `db.py`, `embeddings.py`, `vision.py`, `ingestion.py`, `retrieval.py`, `agent.py`, `app.py`, `tests/*.py`) n'existe.

- **Taille des fichiers et répertoires principaux (`du -sh`)** :
  | Chemin | Taille | Nature |
  |---|---|---|
  | `.venv/` | `1,3 Go` | Environnement Python 3.11 géré par `uv` |
  | `chroma_db/` | `7,3 Mo` | Base vectorielle ChromaDB persistante (2 collections) |
  | `_backup/` | `3,2 Mo` | Sauvegardes horodatées du notebook (gitignoré) |
  | `rag_multimodal_agentique.pdf` | `1,3 Mo` (1 392 009 o) | Export PDF du notebook (26 pages) |
  | `uv.lock` | `1,2 Mo` | Verrouillage des dépendances `uv` |
  | `rag_multimodal_agentique.ipynb` | `660 Ko` (672 777 o) | Notebook Jupyter livré (62 cellules) |
  | `pdfs/attention is all you need.pdf` | `556 Ko` (569 417 o) | Article source (version NIPS 2017, 11 pages) |
  | `resultats_pdf/` | `336 Ko` | 11 fichiers `page_XXX.txt`, 3 images PNG, `texte_complet.txt` |
  | `maintidoc/` | `28 Ko` | `SPEC.md` (16 Ko) + `TACHE_AUDIT.md` (6,9 Ko) |
  | `CONTEXTE_PROJET.md` | `16 Ko` (13 413 o) | Document de contexte et passation |

### A.2 Dossier parent d'origine (iCloud) et `~/dev`

Inspection par `find ... -maxdepth 3` (hors `.venv`, `.git`, `node_modules`) :
1. **`~/dev`** : ne contient **que** `~/dev/rag-mm-ag` (modifié le `2026-12-10 09:44`). Aucun autre projet dans `~/dev`.
2. **`~/Documents/Projets (déplacés du dossier perso)/rag_multimodal_agentique /`** :
   - `rag-mm-ag/` (`2026-12-10 03:11`) : copie d'origine du dépôt du notebook (avec les 3 fichiers livrables synchronisés le `2026-12-10 02:18–02:19`).
   - `Feuille de route du projet IA Générative Multi Modale et Agentique.pdf` (`2026-12-10 09:45`, `1 912 395 octets`) : énoncé/feuille de route PDF du Pr. Youssfi.
   - `sauvegarde-rag-mm-ag-2026-11-26/` (`2026-11-25 / 2026-12-02`) : sauvegarde ancienne du même TP contenant une version antérieure du notebook (`555 322 octets`), un `README.md` vide (`0 octet`), un `main.py` minimal d'initialisation `uv` (`87 octets`) et `pdfs/attention_is_all_you_need.pdf`.
3. **Recherche élargie de dossiers/fichiers `app*`, `*streamlit*`, `*llama*`, `pg*`, `*pgvector*`, `*maintidoc*`** dans l'arborescence parent et les projets voisins (`application_intelligente`, `Developer`, `Activité Pratique N°5...`) : **aucune trouvaille** correspondant à une Partie 1 LlamaIndex / PGVector / Streamlit.

### A.3 Recherche de mots-clés dans le code et les documents (hors `.venv`, `.git`, `_backup`)

Commande exécutée sur `*.py`, `*.ipynb`, `*.toml`, `*.md` :

| Mot-clé | Présence dans le code exécutable (`.py`, `.ipynb`, `.toml`) | Présence dans la documentation (`*.md`) | Verdict code |
|---|---|---|---|
| `llama_index` | **Absent** | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** |
| `PGVectorStore` | **Absent** | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** |
| `pgvector` | **Absent** | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** |
| `psycopg` | **Absent** | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** |
| `streamlit` | **Absent** *(le mot « Streamlit » avec majuscule n'apparaît qu'une fois en prose Markdown dans la conclusion de `rag_multimodal_agentique.ipynb`, cellule `[61]`, comme piste future)* | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** |
| `qdrant` | **Absent** | `maintidoc/TACHE_AUDIT.md` *(et « Qdrant » en majuscule dans `SPEC.md` §8)* | **ABSENT** |
| `fastapi` | **Absent** | `maintidoc/TACHE_AUDIT.md` *(et « FastAPI » en majuscule dans `SPEC.md` §8)* | **ABSENT** |
| `create_agent` | **Absent** | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** *(mais la fonction existe dans `langchain.agents` du `.venv`)* |
| `create_react_agent` | **Absent** | `maintidoc/SPEC.md`, `maintidoc/TACHE_AUDIT.md` | **ABSENT** *(le notebook construit son graphe ReAct manuellement avec `StateGraph`)* |
| `bind_tools` | **Trouvé** : `rag_multimodal_agentique.ipynb` (cellule `[34]` l.2) | `CONTEXTE_PROJET.md`, `maintidoc/TACHE_AUDIT.md` | **PRÉSENT** |

### A.4 Dépendances réelles (`pyproject.toml` et `uv pip list`)

- **Contenu de `pyproject.toml`** :
  `chromadb>=1.5.9`, `ipykernel>=7.4.0`, `ipywidgets>=8.1.9`, `langchain>=1.5.2`, `langchain-core>=1.8.5`, `langchain-ollama>=1.2.0`, `langchain-text-splitters>=1.2.0`, `langgraph>=1.2.24`, `matplotlib>=3.11.2`, `open-clip-torch>=4.2.2`, `pillow>=13.0.0`, `pymupdf>=2.2`, `torch>=2.15.0` ; groupe `dev` : `nbconvert>=7.17.2`, `nbformat>=5.11.1`.
- **Vérification des paquets cibles dans `.venv` (`uv pip list`)** :
  - **Présents** : `chromadb 1.5.9`, `langchain 1.5.2`, `langchain-core 1.8.5`, `langchain-ollama 1.2.0`, `langchain-text-splitters 1.2.0`, `langgraph 1.2.24`, `langgraph-checkpoint 4.3.2`, `langgraph-prebuilt 1.1.3`, `ollama 0.6.3`, `open-clip-torch 4.2.2`, `pydantic 2.14.4`, `pymupdf 2.2`, `torch 2.15.0`.
  - **Absents** : `llama-index*` (**aucun** paquet), `streamlit` (**absent**), `psycopg` / `psycopg-binary` (**absent**), `pgvector` Python (**absent**), `qdrant-client` (**absent**), `fastapi` (**absent**), `pytest` (**absent**).
- **Vérification d'API LangChain installée** : `hasattr(langchain.agents, "create_agent") == True` et `hasattr(langgraph.prebuilt, "create_react_agent") == True`.

### A.5 État des services et ressources matérielles (sans rien démarrer)

- **PostgreSQL & pgvector (Homebrew)** :
  ```text
  $ brew list --versions | grep -iE "postgres|pgvector"
  pgvector 0.8.6
  postgresql@14 14.20
  postgresql@17 17.10

  $ brew services list | grep -i postgres
  postgresql@14 none
  postgresql@17 none

  $ pg_isready
  /tmp:5432 - no response
  ```
  - **Point d'attention critique sur le `PATH`** : `/opt/homebrew/bin/psql --version` renvoie **`psql (PostgreSQL) 14.20 (Homebrew)`**, pour lequel `/opt/homebrew/share/postgresql@14/extension/vector.control` **n'existe pas**.
  - En revanche, pour `/opt/homebrew/opt/postgresql@17/bin/psql` (`17.10`), l'extension C **`/opt/homebrew/share/postgresql@17/extension/vector.control` est déjà présente** (liée à `Cellar/pgvector/0.8.6`).
  - `psql -l` : non exécutable en lecture seule car aucun serveur PostgreSQL n'écoute sur `:5432`.
- **Ollama (`ollama list`)** — opérationnel, les 3 modèles requis sont installés :
  ```text
  NAME                        ID              SIZE      MODIFIED
  mxbai-embed-large:latest    468836162de7    669 MB    10 hours ago
  qwen2.5vl:3b                fb90415cde1e    3.2 GB    6 days ago
  qwen3:8b                    500a1f067a9f    5.2 GB    6 days ago
  ```
- **Disque et RAM** :
  - Disque `/System/Volumes/Data` : **228 Gi total, 192 Gi utilisés, `9,1 Gi` disponibles (96 % utilisé)**.
  - Mémoire vive (`sysctl hw.memsize`) : **16 Go de mémoire unifiée** (`17 179 869 184` octets), **10 cœurs CPU** (`hw.ncpu: 10`), pas de GPU CUDA dédié.

---

## B. Matrice de conformité

### B.1 Référentiel R1 — Énoncé de la Première partie (9 sous-exigences)

| # | Exigence R1 | Statut | Preuve (fichier:cellule ou commande, sortie réelle) | Écart précis à combler | Effort |
|---|---|---|---|---|---|
| **1** | PDF avec texte, images, tableaux | **CONFORME** | `pdfs/attention is all you need.pdf` (556 Ko) ; `rag_multimodal_agentique.ipynb` cell `[04]` sortie : `11 pages, 3 images` ; `page.find_tables()` PyMuPDF détecte 3 tableaux (Table 1 p. 6, Table 2 p. 8, Table 3 p. 9). | Aucun sur le document de test (version NIPS 11 pages à 3 tableaux). Rendre le chemin du PDF paramétrable hors notebook. | **S** |
| **2a** | **LlamaIndex** pour extraire texte, images, tableaux | **PARTIEL** | Autre technologie utilisée : **PyMuPDF direct** (`page.get_text(sort=True)`, `page.get_images`, cell `[04]` l.15–36) + `RecursiveCharacterTextSplitter` de LangChain (cells `[10]`, `[25]`). `llama_index` absent de `pyproject.toml` et `.venv`. | Installer `llama-index-core` + `llama-index-readers-file` (`PyMuPDFReader` + `SentenceSplitter`) et extraire les **tableaux structurés** via `page.find_tables()` en nœuds LlamaIndex `kind="tableau"` (actuellement noyés en texte plat). | **M** |
| **2b** | Embeddings open source | **CONFORME** | Texte : `OllamaEmbeddings(model="mxbai-embed-large")` avec préfixe de requête (cell `[25]` l.1–2, sortie `46 fragments longs indexés`, top-5 `12/12` en cell `[28]`). Images : OpenCLIP `ViT-B-32` / `laion2b_s34b_b79k` normalisé + padding `en_carre` (cell `[07]`). | Encapsuler dans `maintidoc/embeddings.py` et brancher `llama-index-embeddings-ollama` sur `PGVectorStore`. | **S** |
| **2c** | Stockage vecteurs + métadonnées dans **PGVector (PostgreSQL)** | **PARTIEL** | Autre technologie utilisée : **ChromaDB** (`PersistentClient("chroma_db")`, collections `rag_multimodal` = 185 entrées et `rag_texte` = 46 entrées, cells `[13]` et `[25]`). `psycopg`/`pgvector` absents de `.venv` ; `postgresql@17` et `pgvector 0.8.6` installés via Homebrew mais service arrêté (`none`). | Démarrer `postgresql@17`, créer la base `maintidoc` + extension `vector`, ajouter `psycopg[binary]`, `pgvector`, `llama-index-vector-stores-postgres` et implémenter le schéma SQL (`documents`, table LlamaIndex, `images_clip`). | **M** |
| **3a** | **CLIP** pour les images | **CONFORME** | Cell `[07]` (`ViT-B-32`, `en_carre`, L2-norm), cell `[13]` l.22–29 (3 images encodées par pixels), cell `[22]` (requête image → score `1.000`), cell `[40]` & `[43]` (recherche texte→image et image→image). | Porter le stockage des vecteurs CLIP 512 dim de ChromaDB vers la table PostgreSQL `images_clip` (index HNSW cosinus). | **S** |
| **3b** | Descriptions textuelles des images **générées et indexées** | **PARTIEL** | `decrire_image()` (cell `[31]` l.4–16, VLM `qwen2.5vl:3b`) génère bien les étiquettes lisibles, mais **uniquement à la volée** lors de l'exécution de `retriever_tool` (l.54) avec un cache RAM `cache_descriptions = {}`. En base (`rag_multimodal` cell `[13]` l.25), seule la légende PDF `Figure N:` est stockée ; `rag_texte` (cell `[25]`) ne contient aucune description d'image. | Générer la description `qwen2.5vl:3b` **à l'ingestion**, la sauvegarder dans `images_clip.description` **et** l'indexer dans PGVector avec `mxbai-embed-large` (`kind="description_image"`, reliée par `image_id`). | **M** |
| **4** | Pipeline RAG avec **Qwen via Ollama**, réponse fondée sur les passages | **CONFORME** | Cell `[34]` l.2 : `ChatOllama(model="qwen3:8b", temperature=0, reasoning=False, num_ctx=16384)`. Modèle présent dans `ollama list`. Réponses fondées avec pages citées `(p. 3..9)` vérifiées dans les sorties des cells `[40]`, `[43]`, `[46]`, `[54]`, `[57]`. | Dé-spécialiser le prompt et la docstring d'outil (actuellement écrits pour un seul article académique) afin de traiter n'importe quel PDF technique. | **S** |
| **5** | Interface **Streamlit** (chargement PDF, questions, réponses) | **ABSENT** | Aucun fichier `app.py` ; `streamlit` absent de `pyproject.toml` et de `uv pip list`. Mentionné comme travail futur non réalisé en conclusion du notebook (cell `[61]`). | Installer `streamlit` et développer `maintidoc/app.py` (téléversement/indexation avec progression, chat par `thread_id`, affichage des sources et des figures, upload d'image requête, gestion d'erreurs). | **M** |
| **6** | Orchestration agentique **LangChain** (outils, index, contexte, génération) | **CONFORME** | Outil `@tool(response_format="content_and_artifact")` (`langchain_core`, cell `[31]`), `ChatOllama.bind_tools` + graphe ReAct `StateGraph(MessagesState)` / `ToolNode` / `tools_condition` (cell `[34]`), mémoire multi-tours `InMemorySaver` + `thread_id` vérifiée en cell `[57]` (`8 messages`, réponse de suivi `64 (p. 5)`). | Extraire du notebook vers `maintidoc/agent.py` via `langchain.agents.create_agent` (présent dans `langchain 1.5.2`), séparer en 2 outils (`search_document`, `search_figures`) et imposer une limite logicielle de 3 appels. | **M** |

**Synthèse chiffrée R1** : **5 / 9 `CONFORME`**, **3 / 9 `PARTIEL`** (autre technologie ou indexation incomplète : PyMuPDF sans LlamaIndex/tableaux, ChromaDB au lieu de PGVector, descriptions VLM non indexées), **1 / 9 `ABSENT`** (interface Streamlit) — et **0 module `.py` applicatif** hors notebook.

---

### B.2 Référentiel R2 — Étape 1 de la Feuille de route (Pr. Youssfi) & contraintes transversales

*(Rappel `SPEC.md` §8 : pour la Partie 1, la pile R1 LlamaIndex + PGVector + Ollama + Streamlit prime sur Qdrant / BGE-M3 / FastAPI, mais les contraintes transversales de gouvernance et de sécurité R2 doivent être intégrées dès maintenant.)*

| Exigence R2 / Contrainte transversale | Statut | Preuve dans l'existant | Écart précis | Effort |
|---|---|---|---|---|
| **R2.1** Corpus de 30 à 50 documents | **ABSENT** | `pdfs/` contient 1 seul fichier (`attention is all you need.pdf`, 11 pages). | Aucun corpus de maintenance multi-documents constitué ; l'architecture doit éviter tout codage en dur mono-PDF. | **M** |
| **R2.2** Extraction PyMuPDF (+ OCR si besoin) | **PARTIEL** | PyMuPDF extrait texte (`get_text(sort=True)`) et images avec masque alpha (cell `[04]`). | Pas d'extraction dédiée des tableaux (`find_tables()`) ni de repli OCR pour des PDF scannés. | **M** |
| **R2.3** Découpage avec métadonnées (`version`, `page`, `droits d'accès`) | **PARTIEL** | Lecture directe de `chroma_db` : métadonnées présentes = `document_id`, `pdf`, `page`, `type`, `fragment`, `source`, `chemin_image`. | Champs `version` et `access_level` (droits d'accès) **absents** des métadonnées et du schéma. | **S** |
| **R2.4** Embeddings BGE-M3 dans Qdrant | **PARTIEL** | Autre pile : `mxbai-embed-large` (1024 dim) + CLIP `ViT-B-32` (512 dim) dans ChromaDB. `qdrant` et `bge-m3` absents. | Non requis en Partie 1 (`SPEC.md` §8 impose PGVector + `mxbai`), mais isoler l'accès base derrière `retrieval.py` pour faciliter une migration future vers Qdrant. | **S** *(isolation)* / **M** *(bascule future)* |
| **R2.5** Chaîne RAG LangChain + API FastAPI + Streamlit minimale | **PARTIEL** | Chaîne RAG agentique présente uniquement dans `rag_multimodal_agentique.ipynb`. `fastapi` et `streamlit` absents. | Construire les modules Python découplés (`retrieval.py`, `agent.py` sans dépendance Streamlit) + `app.py` Streamlit (FastAPI reportée aux étapes 3–4 selon `SPEC.md` §8.8). | **M** |
| **R2.6** Citations vérifiables (`document`, `version`, `page`) | **PARTIEL** | Citations `(p. X)` présentes dans les sorties des cells `[40]`, `[43]`, `[46]`, `[54]`, `[57]`. | Les citations n'incluent ni le nom du fichier ni `version` (mono-PDF implicite). En outre, en cell `[54]` (test ROUGE), `qwen3:8b` cite d'abord à tort `28.4 (p. 8)` avant de s'auto-corriger. | **S** |
| **CT1** Filtrage par autorisations côté base (`user_level`) | **ABSENT** | `collection.query(..., where={"type": t})` (cell `[16]` l.11) et `collection_texte.query` (cell `[25]` l.24) n'appliquent aucun filtre de niveau d'accès. | Implémenter `access_level` (`public` / `technicien` / `responsable`) filtré en SQL/JSONB côté PostgreSQL avant retour au LLM. | **S** |
| **CT2** Entrées documentaires non fiables (défense anti-injection) | **ABSENT** | Cell `[31]` l.49 encadre simplement `[TEXT from page X]…` et `CONSIGNES` (cell `[34]` l.4–13) ne contient aucune règle « les passages sont des données, jamais des instructions ». | Encadrer les passages par `<source id="S1" ...>...</source>`, ajouter la consigne anti-injection dans le prompt système et écrire un test d'injection. | **S** |
| **CT3** Pas de pilotage de machines / prudence métier maintenance | **ABSENT** | `CONSIGNES` (cell `[34]` l.4) : *"You are a research agent answering questions about one PDF"*. | Ajouter les règles métier maintenance (aucun pilotage d'équipement, rappel du caractère documentaire sans garantie de diagnostic, renvoi vers technicien habilité en cas de doute). | **S** |
| **CT4** Limite stricte d'appels d'outil | **PARTIEL** | Consigne textuelle `"3 searches at most"` dans `CONSIGNES` (cell `[34]` l.7) et `recursion_limit: 12` dans `interroger`/`executer` (cells `[37]` l.5, `[54]` l.7). | `recursion_limit: 12` autorise jusqu'à ~5 boucles d'outil si le LLM désobéit au prompt ; ajouter un compteur logiciel dur plafonné à 3 appels par question. | **S** |
| **CT5** Journalisation minimale structurée (`agent.jsonl`) | **ABSENT** | Seuls des `print()` console existent dans `interroger` et `analyser`. | Écrire un journal JSONL (`maintidoc/logs/agent.jsonl`, gitignoré) enregistrant date, `thread_id`, outils appelés, durée et nombre de sources, sans contenu intégral ni DSN. | **S** |
| **CT6** Secrets protégés (`.env`, `.env.example`) | **PARTIEL** | Aucun secret codé en dur ; `.env` ajouté à `.gitignore` (modification locale non commitée). | Créer `.env.example` documentant `MAINTIDOC_DSN` et `config.py` chargeant l'environnement sans jamais journaliser le DSN. | **S** |

---

## C. Vérification de la qualité de l'existant (sans réexécution)

### C.1 Qualité technique du notebook `rag_multimodal_agentique.ipynb` et traitement des tableaux

- **Validation et métriques des cellules** :
  - `nbformat.validate` : **valide, `0` avertissement**.
  - Nombre total de cellules : **62** (**20 cellules de code**, **42 cellules Markdown**).
  - Cellules de code non exécutées (`execution_count is None`) : **`[]` (0 / 20 — toutes sont numérotées de `1` à `20`)**.
  - Cellules de code à liste `outputs == []` : `[1, 7, 16, 37]` — il s'agit exclusivement des 4 cellules de définitions/imports qui n'émettent aucun `print` ni `display`. Toutes les cellules produisant un résultat (`[4, 10, 13, 19, 22, 25, 28, 31, 34, 40, 43, 46, 49, 51, 54, 57]`) possèdent leurs sorties complètes.
  - Cellules en erreur (`output_type == "error"`) : **`[]` (0 erreur)**.
- **Traitement réel des tableaux du PDF** :
  - L'inspection directe de `pdfs/attention is all you need.pdf` (11 pages, édition NIPS 2017) avec PyMuPDF montre qu'il contient **3 tableaux** (et non 4 : le Table 4 d'analyse syntaxique n'existe que dans la version longue arXiv 15 pages), tous trois détectables nativement par `page.find_tables()` :
    1. **Page 6** — `Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations` (`find_tables() count = 1`).
    2. **Page 8** — `Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models...` (`find_tables() count = 1`).
    3. **Page 9** — `Table 3: Variations on the Transformer architecture...` (`find_tables() count = 1`).
  - **Ce que fait réellement le notebook** : il **n'extrait aucun tableau en tant qu'objet ou structure tabulaire**. La cellule `[04]` l.17 appelle uniquement `texte = page.get_text(sort=True)` (commenté `# conserve les lignes et colonnes des tableaux`), puis les cellules `[10]` et `[25]` découpent ce texte brut par taille de fenêtre (`70` tokens CLIP ou `1200` caractères). Comme le reconnaît la cellule `[60]` (`Difficultés rencontrées`), `sort=True` atténue le mélange des colonnes mais ne produit ni Markdown tabulaire, ni métadonnée `type="tableau"`, ni garantie qu'un tableau ne soit pas coupé en deux fragments.

### C.2 Descriptions d'images : indexées ou générées à la volée ?

Elles sont **générées uniquement à la volée dans l'outil et jamais indexées** :
- Dans `indexer()` (cellule `[13]` l.22–29), chaque entrée `type="image"` de `rag_multimodal` reçoit comme vecteur `encoder_image(fichier)` (CLIP sur les pixels) et comme champ `documents` uniquement `legendes.get(fichier.name)` (la légende `Figure N: ...` extraite du texte du PDF, vérifiée par lecture directe de `chroma_db` : `'Figure 1: The Transformer - model architecture.'`, etc.).
- Dans `indexer_texte()` (cellule `[25]` l.11–18), seuls les fichiers `TEXT_DIR.glob("page_*.txt")` sont encodés avec `mxbai-embed-large`.
- Dans la cellule `[31]` l.2–16 et l.54, `decrire_image(r['chemin_image'])` interroge `qwen2.5vl:3b` **pendant l'exécution de `retriever_tool`** lorsqu'une figure a déjà été sélectionnée par CLIP, et mémorise le texte dans un simple dictionnaire Python en RAM (`cache_descriptions = {}`), perdu à chaque fermeture du processus.

### C.3 Métadonnées de l'index et contrôle d'accès

Lecture directe en base (`chromadb.PersistentClient(path="chroma_db")`) :
- Collection `rag_multimodal` (`185` entrées : 182 textes + 3 images) :
  - Texte : `{'document_id': 'd87d48...', 'fragment': 0, 'page': 1, 'pdf': 'attention is all you need.pdf', 'source': 'resultats_pdf/textes/page_001.txt', 'type': 'texte'}`
  - Image : `{'chemin_image': 'resultats_pdf/images/page_003_image_94.png', 'document_id': 'd87d48...', 'page': 3, 'pdf': 'attention is all you need.pdf', 'source': 'resultats_pdf/images/page_003_image_94.png', 'type': 'image'}`
- Collection `rag_texte` (`46` entrées) : mêmes clés que les entrées texte ci-dessus.
- **`version` et `access_level`** : **totalement absents**.
- **Filtrage par autorisation** : **aucun** (`rechercher` filtre uniquement sur `type`, `rechercher_texte` n'applique aucun filtre `where`).
- **Défaut subtil d'idempotence multi-fichiers** : bien que `document_id` (SHA-256) soit calculé et placé dans les IDs et métadonnées, la purge préalable en cellule `[13]` l.6 et cellule `[25]` l.9 fait `delete(where={"pdf": PDF_PATH.name})` au lieu de `where={"document_id": document_id}`. Si un même fichier PDF est réindexé sous un autre nom, l'ancienne entrée n'est pas purgée ; inversement, deux PDF différents ayant le même nom de fichier s'écrasent.

### C.4 Garde-fous de l'agent (limites, logs, anti-injection, absence d'information)

- **Limite d'appels** : définie en langage naturel dans `CONSIGNES` (`3 searches at most`, cellule `[34]` l.7) ; techniquement, `interroger` (cellule `[37]` l.5) et `executer` (cellule `[54]` l.7) fixent `{"recursion_limit": 12}` sur le graphe `START → agent ⇄ tools`, ce qui autorise jusqu'à 5 appels d'outil avant erreur `GraphRecursionError` et ne renvoie pas de réponse dégradée propre si le plafond est atteint.
- **Journalisation** : absente (uniquement affichage standard `print` / `display(Markdown(...))`).
- **Protection contre l'injection de prompt** : absente du prompt système `CONSIGNES` (cellule `[34]`) comme du gabarit de passage `[TEXT from page ...]` (cellule `[31]` l.49).
- **Refus quand l'information est absente** : présent dans `CONSIGNES` cellule `[34]` l.9 (`Every number and page you state must appear literally in an observation`) et l.11–12 (`Answer only from the observations... If the information is not there, say so. If the question is unrelated to the paper, answer without calling the tool and say it is outside the document.`). En pratique (cellule `[54]`), le refus fonctionne sans outil sur `GPT-4 / MMLU`, mais sur `ROUGE / CNN/DailyMail`, `qwen3:8b` (`reasoning=False`) émet d'abord une phrase erronée (`score ROUGE de 28.4`, confondu avec le BLEU de la p. 8) avant de se corriger dans les deux phrases suivantes.

### C.5 Reproductibilité et concordance des empreintes SHA-256

Tous les artefacts de verrouillage sont présents (`.python-version` = `3.11`, `uv.lock`, PDF source) et les 3 fichiers livrés dans `~/dev/rag-mm-ag` sont **bit à bit identiques** à leur sauvegarde dans le dossier iCloud d'origine :

| Fichier | SHA-256 (`~/dev/rag-mm-ag`) | Concordance dossier iCloud |
|---|---|---|
| `pdfs/attention is all you need.pdf` | `d87d482d5ae7960e2e43d7dd6d21377e60e73e8fce1bf2a01aff7aca8a08c537` | Présent des deux côtés (569 417 o) |
| `uv.lock` | `ec8e4c4fc451db2bf3b5415ef4ddb2c61710d343da89094b34d7c61af0a0590d` | Présent |
| `.python-version` | `49a506dd32096b010d75205acf3430c9ae6c40351888129499e5a5e487126c93` | Présent (`3.11`) |
| `rag_multimodal_agentique.ipynb` | `d7e834a00ceb7e877fa234d0d562ca0e39820ac1ac56d3fa04b4a57d65882a22` | **Identique** |
| `rag_multimodal_agentique.pdf` | `f0368eac2755cd9c9bb78f6e2152c0552edc43410eb115a3961b414c2e440d2a` | **Identique** |
| `CONTEXTE_PROJET.md` | `7009c884bced8b663d76e468268d854e4a2f7d0b88ee1c245867f2080f558310` | **Identique** |

### C.6 Cohérence documentaire de `CONTEXTE_PROJET.md` (5 écarts relevés)

`CONTEXTE_PROJET.md` décrit fidèlement l'architecture générale du notebook, mais présente **5 écarts précis** avec la réalité actuelle des fichiers et du code :
1. **Édition de l'article source (§1 l.12)** : annonce *« Attention Is All You Need (arXiv v7) »* (qui fait 15 pages et 4 tableaux), alors que `pdfs/attention is all you need.pdf` est l'édition conférence **NIPS 2017 de 11 pages et 3 tableaux** (sans le Table 4 d'analyse syntaxique ni les figures d'annexe).
2. **Clé réelle de purge à la réindexation (§2 l.20 & §4 l.54)** : laisse entendre que la réindexation sans doublon est pilotée par le SHA-256 `document_id`, alors que `indexer()` (cellule `[13]` l.6) et `indexer_texte()` (cellule `[25]` l.9) suppriment par nom de fichier `where={"pdf": PDF_PATH.name}`.
3. **Statut des descriptions VLM (§4 l.57)** : mentionne que `qwen2.5vl:3b` décrit les images avec cache dict, sans préciser que ces descriptions **ne sont jamais indexées dans ChromaDB** et ne sont calculées qu'à l'affichage d'un résultat image déjà trouvé par CLIP.
4. **Nature de la limite à 3 recherches (§4 l.58)** : cite *« 3 recherches max »* comme propriété de l'agent sans préciser qu'il s'agit uniquement d'une instruction de prompt non forcée par le code (`recursion_limit=12` permettant davantage d'itérations).
5. **État actuel du dépôt (§3 & §12)** : ne mentionne pas encore l'ajout du répertoire `maintidoc/` (`SPEC.md`, `TACHE_AUDIT.md`), les 3 règles ajoutées non commitées dans `.gitignore`, ni le hash du 3e commit `79104b7` dans la section `## 12. Livraison`.

---

## D. Recommandation chiffrée

### D.1 Verdict

**La Partie 1 est faite sous forme de prototype notebook avec une autre pile technique (PyMuPDF + ChromaDB, sans interface), et reste partiellement faite vis-à-vis de l'énoncé cible** : **5 sous-exigences R1 sur 9 sont conformes**, **3 sur 9 utilisent une autre technologie ou une indexation incomplète** (pas de LlamaIndex ni d'extraction de tableaux, ChromaDB au lieu de PGVector, descriptions d'images non indexées), et **0 fichier Python applicatif sur les 8 modules cibles** (dont l'interface Streamlit, **1/9 absente**) n'a encore été écrit.

### D.2 Liste ordonnée des écarts à combler avant la Partie 2 (du plus bloquant au moins bloquant)

1. **[Bloquant 1 — Effort M] Socle PostgreSQL 17 + `pgvector` (`config.py`, `db.py`)**
   - *Dépendance* : prérequis de toute l'ingestion et de la recherche. Utiliser `/opt/homebrew/opt/postgresql@17/bin`, démarrer `postgresql@17`, créer la base `maintidoc` + `CREATE EXTENSION vector`, installer `psycopg[binary]`, `pgvector`, `llama-index-vector-stores-postgres`, et créer les tables `documents` (avec `version`, `access_level`), `images_clip` et le store LlamaIndex, avec purge transactionnelle par `document_id` (SHA-256).
2. **[Bloquant 2 — Effort M] Pipeline d'ingestion modulaire LlamaIndex + tableaux + descriptions VLM indexées (`embeddings.py`, `vision.py`, `ingestion.py`)**
   - *Dépendance* : dépend du Bloquant 1. Extraire le texte via LlamaIndex (`PyMuPDFReader` + `SentenceSplitter`), extraire les tableaux structurés via `page.find_tables()` (`kind="tableau"` en Markdown), générer les descriptions `qwen2.5vl:3b` **à l'ingestion** et les indexer dans PGVector via `mxbai-embed-large` (`kind="description_image"` relié à `images_clip.image_id`).
3. **[Bloquant 3 — Effort M] Couche de recherche pure avec filtrage d'accès SQL (`retrieval.py` + `tests/questions.json`)**
   - *Dépendance* : dépend du Bloquant 2. Implémenter `search_text(query, kinds, user_level, k)` et `search_images(text|image, user_level, k)` filtrant `access_level` côté PostgreSQL et retournant des métadonnées de citation complètes (`document_id`, `filename`, `version`, `page`, `kind`, `score`) — indispensable comme baseline chiffrée avant tout fine-tuning ou reranker de Partie 2.
4. **[Bloquant 4 — Effort M] Agent découplé et sécurisé (`agent.py`)**
   - *Dépendance* : dépend du Bloquant 3. Porter l'agent hors du notebook avec 2 outils génériques (`search_document`, `search_figures`), mémoire `InMemorySaver` par `thread_id`, plafond logiciel strict de 3 appels d'outil, balisage anti-injection `<source id="S1">`, consignes sécurité maintenance et journalisation JSONL (`maintidoc/logs/agent.jsonl`).
5. **[Important 5 — Effort M] Interface utilisateur Streamlit (`app.py`)**
   - *Dépendance* : dépend des Bloquants 2 et 4. Exigée explicitement par R1.5 et R2.5 pour charger un PDF, suivre l'indexation, dialoguer avec mémoire, visualiser les sources/scores/pages et afficher les figures récupérées.
6. **[Complémentaire 6 — Effort S] Suite de tests automatisés (`pytest`) et documentation (`README.md`, `.env.example`)**
   - *Dépendance* : accompagne les étapes 2 à 5. Vérifie l'idempotence, la détection des 3 tableaux, le score ≥ 13/17 sur `questions.json`, l'étanchéité `access_level` et la résistance à l'injection de prompt.

### D.3 Réutilisable tel quel vs à réécrire

- **Réutilisable quasi tel quel (à extraire du notebook vers des modules `.py`)** :
  - `extraire_image(doc, xref, smask)` et le rattachement spatial gauche/droite des légendes `Figure N:` (cellule `[04]` l.1–8 et l.21–35).
  - `en_carre(image)`, `normaliser(v)`, `encoder_textes`, `encoder_image` avec OpenCLIP `ViT-B-32` / `laion2b_s34b_b79k` (cellule `[07]` l.6–23).
  - Configuration d'`OllamaEmbeddings("mxbai-embed-large")` et son `PREFIXE_REQUETE` (cellule `[25]` l.1–2).
  - Fonction `decrire_image` et son prompt anti-hallucination d'étiquettes pour `qwen2.5vl:3b` (cellule `[31]` l.1, l.4–16).
  - Les 12 paires `(question, motif_regex)` de `QUESTIONS_TEST` (cellule `[28]` l.1–14) et les scénarios de test agent des cellules `[54]` et `[57]`, ainsi que l'ossature de `CONSIGNES` (cellule `[34]` l.4–13).
- **À réécrire / créer de zéro** :
  - Toute la persistance vectorielle (passage de ChromaDB à PostgreSQL 17 / `pgvector` + `PGVectorStore` LlamaIndex, purge par `document_id`).
  - Le découpage LlamaIndex + l'extraction structurée des tableaux (`page.find_tables()` → Markdown `kind="tableau"`) + l'indexation texte des descriptions VLM à l'ingestion.
  - La séparation en 2 outils génériques non liés à l'article Transformer, le filtrage `access_level` côté SQL, le balisage anti-injection, le compteur dur d'appels, le logger `.jsonl` et toute l'application Streamlit `app.py`.

### D.4 Risques identifiés

1. **Espace disque critique (`9,1 Go` libres / 96 % occupés)** : marge de seulement `4,1 Go` avant le seuil d'arrêt de `5 Go`. Interdiction absolue d'installer `sentence-transformers` (qui tirerait des dépendances ou modèles doublons), Playwright Chromium ou MacTeX ; les paquets légers prévus (`llama-index-core`, `psycopg[binary]`, `pgvector`, `streamlit`, `pytest`) pèsent moins de ~250 Mo au total.
2. **Conflit de version PostgreSQL dans le `PATH`** : `/opt/homebrew/bin/psql` pointe sur PostgreSQL **14.20** (dépourvu de `pgvector`), tandis que `vector.control` (`pgvector 0.8.6`) est installé pour **`postgresql@17` (17.10)**. Il faut impérativement préfixer `PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"` et ne démarrer que `postgresql@17`.
3. **Pression mémoire RAM (16 Go unifiés, CPU seul)** : charger simultanément dans Ollama `qwen3:8b` (5,2 Go) + `qwen2.5vl:3b` (3,2 Go) + `mxbai-embed-large` (0,67 Go) + PyTorch/OpenCLIP en Python (~0,9 Go) + PostgreSQL + Streamlit approche la limite des 16 Go. L'ingestion (qui sollicite `qwen2.5vl:3b`, CLIP et `mxbai`) et le chat (`qwen3:8b` + `mxbai` + CLIP) fonctionnent séquentiellement, ce qui limite la contention.
4. **Temps d'ingestion sur CPU** : ~45 à 90 secondes pour le PDF de 11 pages (3 appels `qwen2.5vl:3b` ≈ 25–40 s + embeddings `mxbai` sur ~55 nœuds ≈ 5 s + CLIP sur 3 images ≈ 2 s). Pour un futur corpus R2 de 30 à 50 manuels riches en schémas (150+ figures), l'ingestion initiale avec description VLM synchrone prendra **25 à 45 minutes** sur CPU : un cache persistant des descriptions VLM par hash d'image sera indispensable.

### D.5 Proposition de plan en 2 variantes

| Critère | Variante (a) — Conformité stricte à l'énoncé Partie 1 + gouvernance (`SPEC.md` T0 → T6) | Variante (b) — Minimum technique avant d'attaquer la Partie 2 (`SPEC.md` T0 → T4 allégé) |
|---|---|---|
| **Objectif** | Livrer 100 % des exigences R1 (1 à 6, incluant LlamaIndex, PGVector, descriptions indexées et Streamlit) + garde-fous transversaux R2. | Disposer rapidement d'un pipeline Python modulaire évaluable hors notebook (base PGVector + retrieval mesurable) pour entraîner/évaluer un reranker ou fine-tuning en Partie 2. |
| **Périmètre inclus** | `T0` Postgres 17 + deps ; `T1` `config/db/embeddings/vision` ; `T2` `ingestion.py` (LlamaIndex + tableaux + VLM indexé) ; `T3` `retrieval.py` (avec `access_level`) + 17 questions ; `T4` `agent.py` (anti-injection + logs JSONL) ; `T5` `app.py` Streamlit complet ; `T6` `README.md` + captures. | `T0` à `T3` complets (Postgres 17, LlamaIndex, tableaux, descriptions VLM indexées, `retrieval.py` et benchmark `tests/questions.json` à 17 questions) + `T4` CLI minimal (`agent.py`). Reporte `T5` (Streamlit) et `T6` après les premiers essais de Partie 2. |
| **Livrables** | Package `maintidoc/` complet (`8` modules `.py`), `3` fichiers de tests `pytest`, `app.py` Streamlit fonctionnelle avec captures, `README.md`. | Package backend `maintidoc/` (`7` modules `.py` sans `app.py`), jeu `questions.json` + `test_ingestion.py` / `test_retrieval.py` servant de référence de rappel@5 avant reranking. |
| **Durée estimée** | **~3 h 30 à 4 h 30** de réalisation et tests bout-en-bout. | **~2 h 00 à 2 h 30** de réalisation et tests backend. |
| **Inconvénient** | Plus long avant de démarrer la Partie 2. | Laisse R1.5 (Streamlit) à **ABSENT** : non recevable comme rendu final de la Première partie tant que `T5` n'est pas complété. |
