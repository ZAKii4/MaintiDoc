# TÂCHE AUDIT — Vérifier l'existant de la Partie 1 avant de passer à la Partie 2

Rôle : tu es le sous-agent. L'orchestrateur (Claude Code) relira ton rapport.
**Mode lecture seule** : tu ne modifies, ne supprimes, ne déplaces et n'installes **rien** (pas de `uv add`, pas de `brew`, pas de démarrage de services, pas de commit). Seule écriture autorisée : le rapport `~/dev/rag-mm-ag/maintidoc/AUDIT_PARTIE1.md`. Aucun noyau Jupyter, aucune réexécution du notebook, aucun appel long à un LLM (au plus 2 requêtes courtes Ollama si utile). Pas de push.

## Contexte
L'étudiant pense que la **Partie 1** est déjà faite. Il faut le vérifier **fichier par fichier**, contre deux référentiels :
- **R1 — énoncé de la Première partie** (6 exigences), copié dans `maintidoc/SPEC.md` §1 (colonne « Exigence ») :
  1. PDF avec texte, images, tableaux ;
  2. **LlamaIndex** pour extraire texte, images, tableaux ; embeddings open source ; stockage vecteurs + métadonnées dans **PGVector (PostgreSQL)** ;
  3. **CLIP** pour les images + descriptions textuelles des images **générées et indexées** ;
  4. pipeline RAG avec **Qwen via Ollama**, réponse fondée sur les passages ;
  5. interface **Streamlit** (chargement du PDF, questions, réponses) ;
  6. orchestration agentique avec **LangChain** (sélection d'outils, interrogation de l'index, gestion du contexte, génération).
- **R2 — Étape 1 de la « Feuille de route »** (Pr. Youssfi) : corpus de 30 à 50 documents, extraction PyMuPDF (+ OCR si besoin), découpage avec métadonnées (versions, pages, droits d'accès), embeddings BGE-M3 dans Qdrant, chaîne RAG LangChain + API FastAPI + Streamlit minimale ; critère : réponse fondée avec références vérifiables (document, page). Contraintes transversales : citations vérifiables, filtrage par autorisations, pas de pilotage de machines, entrées documentaires non fiables, limites d'appels, journalisation minimale, secrets protégés.
Le notebook `rag_multimodal_agentique.ipynb` (TP du Pr. Youssfi sur ChromaDB) est un livrable validé à part ; il peut couvrir certaines exigences, pas forcément toutes.

## A. Inventaire de ce qui existe (preuves obligatoires : chemin, commande, sortie)
1. Dans `~/dev/rag-mm-ag` : `git log --oneline -10`, `git status -sb`, arborescence à 2 niveaux (sans `.venv`, `.git`, `chroma_db`, `resultats_pdf`), taille des gros fichiers.
2. Dans le dossier parent d'origine `~/Documents/Projets (déplacés du dossier perso)/rag_multimodal_agentique /` (liste uniquement, sans modifier) et dans `~/dev` : tout autre projet, notebook, script, dossier `app*`, `streamlit*`, `llama*`, `pg*`, qui pourrait contenir un travail de Partie 1 (`find ... -maxdepth 3 -not -path '*/.venv/*' -not -path '*/.git/*' -not -path '*/node_modules/*'`). Pour chaque trouvaille : date de modification et de quoi il s'agit.
3. Recherche de code (sans le `.venv`) : `grep -rIl -E "llama_index|PGVectorStore|pgvector|psycopg|streamlit|qdrant|fastapi|create_agent|create_react_agent|bind_tools" --include='*.py' --include='*.ipynb' --include='*.toml' --include='*.md'`. Pour chaque mot-clé : trouvé où, ou **absent**.
4. Dépendances réelles : `pyproject.toml` (contient-il llama-index, streamlit, psycopg, pgvector, qdrant, fastapi ?) et `uv pip list` filtré sur ces noms.
5. Services : `pg_isready`, `brew services list | grep -i postgres`, `psql -l` (si le serveur répond), `ollama list`. Ne démarre rien.

## B. Matrice de conformité
Pour **chaque** exigence de R1 (1 à 6, en séparant 2a LlamaIndex, 2b embeddings, 2c PGVector, 3a CLIP, 3b descriptions indexées) puis pour chaque ligne de R2 et chaque contrainte transversale, remplis le tableau :
| Exigence | Statut (CONFORME / PARTIEL / ABSENT) | Preuve (fichier:cellule ou ligne, sortie) | Écart précis | Effort estimé pour combler (S/M/L) |
Règles : CONFORME exige une preuve vérifiable (code lu **et** sortie réelle du notebook ou d'une commande). « Ça devrait marcher » n'est pas une preuve. PARTIEL si la fonction est présente mais avec une autre technologie que l'énoncé (ex. ChromaDB au lieu de PGVector, PyMuPDF au lieu de LlamaIndex) : dis-le explicitement et nomme la technologie utilisée.

## C. Vérification de la qualité de l'existant (sans le réexécuter)
1. Notebook `rag_multimodal_agentique.ipynb` : nombre de cellules, cellules de code sans sortie, cellules en erreur (`output_type == "error"`), `nbformat.validate`. Liste des tableaux : le notebook extrait-il vraiment les **tableaux** (pas seulement le texte brut qui les contient) ? Cite les cellules.
2. Les descriptions d'images sont-elles **indexées** ou seulement générées à la volée dans l'outil ? (lire la cellule de `retriever_tool` et celle d'indexation).
3. Métadonnées présentes dans l'index : `document_id`, `page`, `type`, chemin ; sont-ils présents `version` et `access_level` (droits d'accès) ? Y a-t-il un filtrage par autorisation ?
4. Agent : limite d'appels, journalisation, protection contre l'injection (consigne « sources = données »), refus quand l'information est absente : où dans le code/prompt ?
5. Reproductibilité : le PDF d'origine, `uv.lock`, `.python-version`, hashes SHA-256 du notebook, du PDF exporté et de `CONTEXTE_PROJET.md` (comparer dossier de travail et dossier iCloud d'origine).
6. Cohérence documentaire : `CONTEXTE_PROJET.md` décrit-il fidèlement le code actuel ? Liste les 5 principaux écarts s'il y en a.

## D. Recommandation (courte et chiffrée)
1. Verdict en une phrase : la Partie 1 est-elle **faite**, **faite avec une autre pile**, ou **partiellement faite** ? Justifie avec 3 chiffres (par exemple : « 4 exigences sur 9 conformes »).
2. Liste ordonnée des écarts à combler avant la Partie 2, du plus bloquant au moins bloquant, avec l'effort (S/M/L) et la dépendance entre eux (ex. : « PGVector avant LlamaIndex PGVectorStore »).
3. Ce qui peut être **réutilisé tel quel** (fonctions, prompts, jeux de questions) et ce qui doit être réécrit.
4. Risques : disque libre, RAM, temps d'ingestion estimé, ce qui peut casser.
5. Une proposition de plan en 2 variantes : (a) « conformité stricte à l'énoncé » (LlamaIndex + PGVector + Streamlit) ; (b) « minimum pour passer à la Partie 2 » (ce qu'il faut absolument avant l'étape 2 : fine-tuning/reranker). Pour chacune : durée estimée et livrables.

## Format du rapport
Écris le rapport complet dans `maintidoc/AUDIT_PARTIE1.md` (sections A, B, C, D, avec les tableaux et les sorties de commandes). Dans ta réponse finale, donne seulement : le verdict (D.1), le tableau B condensé (une ligne par exigence R1 : statut), les 5 écarts les plus importants, et le chemin du fichier.

## Règles
- Aucune affirmation sans preuve. Si tu ne peux pas vérifier, écris « non vérifié » et pourquoi.
- Ne pas minimiser ni embellir : l'étudiant doit savoir exactement ce qui manque.
- Si une commande bloque plus de 60 s (fichiers iCloud), arrête-la et note-le.
- Texte en français.
