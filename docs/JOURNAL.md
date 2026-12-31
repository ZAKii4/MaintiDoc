# Journal des tâches

## Tâche 1 : T4, sécurisation et T5

- **Fait** : filtre `kinds` et `num_ctx` corrigés, chemins d'image restreints, ingestion atomique, interface Streamlit.
- **Preuve** : commits `bd06a43`, `fbc0792` et « MaintiDoc T5 » ; suite complète 16 passed ; benchmark 16/17 ; 3 passages « injection or table_bleu » verts.
- **Problèmes** : la question Q05 du benchmark (« dimension of the model dmodel ») sort du top 5 ; l'agent donnait un score BLEU quand on demandait ROUGE, corrigé (voir D2).

## Tâche 2 : manuel de maintenance FAA, chapitre 1

- **Fait** : chapitre 1 extrait et indexé en accès technicien (28 pages, 110 fragments, 4 tableaux, 29 figures, 29 descriptions), filtre d'images, manuel par défaut, 16 nouveaux tests.
- **Preuve** : 32 passed en 267 s ; benchmark du manuel 12/12, benchmark de l'article 16/17 ; ingestion en 87,8 s sans cache VLM ; aucun résultat du manuel pour un utilisateur public.
- **Problèmes** : corrigés, tableau 1-5 aux colonnes collées, chiffres inventés par le VLM, agent répondant sans chercher. Restants, descriptions de photos parfois fausses (tracteur p. 20 vu comme une tondeuse, groupe de démarrage p. 25 vu comme une petite voiture) ; la légende exacte est toujours indexée à côté.

## Tâche 3 : démonstration sur le manuel

- **Fait** : 7 captures refaites avec les deux documents (accueil, indexation, procédure, valeur de tableau, figure, erreur PostgreSQL).
- **Preuve** : `maintidoc/docs/01` à `07`, ouvertes et vérifiées une par une ; réponses en 16 à 24 s ; suite 32 passed.
- **Problèmes** : aucun dans l'application. Le modèle fait parfois une faute de français (« le anneau »).

## Tâche 4 : robustesse

- **Fait** : nettoyage automatique des données de test, historique limité, sortie structurée Pydantic, plus de dossier d'images vide.
- **Preuve** : 36 passed en 298 s ; base, dossiers et journal identiques avant et après la suite ; prompt de 3 001 jetons après 10 tours chargés.
- **Problèmes** : la suite dure environ 5 minutes, car les tests partagent la base et le LLM et ne peuvent pas tourner en parallèle.

## Tâche 5 : README et documentation

- **Fait** : `maintidoc/README.md`, port 5433 et `num_ctx` corrigés dans `SPEC.md`, édition de l'article et section MaintiDoc dans `CONTEXTE_PROJET.md`, chemins personnels retirés des documents.
- **Preuve** : commandes du README suivies dans un clone neuf, avec un environnement vide : `uv sync`, indexation des 2 PDF, interface en HTTP 200 sur 127.0.0.1 ; suite 36 passed en 313 s.
- **Problèmes** : `brew install` et `ollama pull` n'ont pas été rejoués, car tout était déjà installé.

## Tâche 6 : rapport et démonstration

- **Fait** : `docs/RAPPORT.md`, `docs/rapport_partie1.pdf` (7 pages), `docs/DEMO.md` ; plan de l'étape 2 (tâche 8) dans `docs/PLAN_ETAPE2.md`.
- **Preuve** : PDF vérifié page par page ; suite 36 passed in 308.17s.
- **Problèmes** : la démonstration n'a pas été chronométrée par une personne ; les durées viennent des temps de réponse mesurés.

## Tâche 7 : publication

- **Fait** : contrôle de confidentialité, envoi de la branche `maintidoc`, pull request vers `main`, sans fusion.
- **Preuve** : aucun chemin personnel, adresse ou jeton dans les fichiers suivis du projet ; `HANDOFF.md`, `.env`, `data/` et `logs/` non suivis ; dernière suite sur ce code, 36 passed en 308 s.
- **Problèmes** : l'historique du premier commit contient encore quelques chemins locaux, retirés ensuite. Le corriger demanderait de réécrire l'historique, ce qui n'est pas autorisé.

## Audit avant fusion

- **Fait** : la phrase d'absence n'écrase plus une réponse utile (D13) ; écarts avec la section 4 du SPEC décrits dans le rapport ; PDF régénéré.
- **Preuve** : 2 nouveaux tests, en échec avant la correction ; 38 tests réussis sur 38 en 252 s, en trois groupes simultanés (écriture en base, LLM sur le manuel, lecture seule).
- **Problèmes** : le rapport affirmait que l'agent traduit toujours sa requête en anglais, ce qui est faux ; texte corrigé. `clarification_demandee` vaut vrai pour une simple salutation qui finit par une question ; ce champ n'est pas affiché et sera repris à l'étape 2.

## Question hors sujet

- **Fait** : sans source pertinente, le code répond « Cette question sort du périmètre des documents indexés. » à la place du LLM (D14) ; ligne « Hors sujet » du rapport et PDF à jour.
- **Preuve** : 3 tests avec LLM simulé et 1 test réel sur la capitale du Maroc ; 42 tests réussis sur 42 en 357 s, en trois groupes simultanés.
- **Problèmes** : « Quel est le symbole chimique de l'or ? » passe encore le seuil (0,58), et le LLM répond « Au » avec un avertissement.

## Recherche bilingue et citations

- **Fait** : recherche en français et en anglais (D15), citations inventées retirées du texte (D16), question M13 sur le démarreur.
- **Preuve** : 47 tests réussis sur 47 en 636 s ; test du démarreur réussi 3 fois sur 3 (3 à 5 minutes, p. 13) ; manuel 13/13 ; filtre hors sujet 28/29 avec le seuil de 0,55.
- **Problèmes** : environ 1,5 s de plus par recherche. Une première version donnait la bonne durée avec un mauvais nom de fichier : l'exemple de la consigne était recopié.

# Dépôt officiel : étapes 1 bis à 4

Pour reprendre : lire la dernière entrée, sa ligne « Prochaine action », puis `git log`.

## Étape 1 bis : consolidation

- **Fait** : tag `v0-partie1-initiale` poussé ; historique importé et fusionné avec v0 ; README à la racine ; `docs/ANCIENNE_VERSION.md` ; outil `lire_page` et ses 3 tests ; dépendances du TP retirées.
- **Preuve** : `git merge-base --is-ancestor d9b4642 HEAD` réussi ; indexation du manuel en 162 s sans cache ; manuel 13/13 dans le top 5.
- **Prochaine action** : suite complète dans un clone neuf, PR vers `main`, fusion, tag `v1`, puis fermer la PR n° 1 de `rag-multimodal-agentique`.
- **Premier essai en clone neuf** : 49 tests sur 50. `test_memory_followup_dimension_per_head` échouait : la première recherche ne donnait que 5 passages, au lieu de 8, quand le LLM écrivait sa requête en anglais, et la page 5 était au 6e rang. Code corrigé, test sans LLM ajouté, question réussie 3 fois sur 3.
- **Second essai en clone neuf** : 51 tests réussis sur 51 en 606 s (16 écriture et agent, 27 lecture, 8 agent sur le manuel) ; interface en HTTP 200.
- **Prochaine action** : fusion, tag `v1`, fermeture de l'ancienne PR, puis mesures de l'étape 2.

- **Fin de l'étape 1 bis** : PR n° 1 fusionnée, tag `v1` ; PR n° 1 de `rag-multimodal-agentique` fermée sans fusion, branche `maintidoc` conservée.

## Étape 2 : multimodalité et reranker (branche etape2)

- **Fait** : bge-m3, fusion, reranker initial par défaut, reranker adapté, 1 114 paires, seuil par modèle, analyse de photo corrigée, rapport.
- **Preuve** : `docs/RAPPORT_ETAPE2.md` et `evaluation/resultats/*.json`.
- **Problèmes** : le premier entraînement a rempli la mémoire et le disque (3,4 Go libres) : gradients cumulés et mémoire MPS limitée. L'analyse de photo demandait toujours une précision : voir D24. Le modèle de vision prend 11 Go : attendre que le disque remonte à 6 Go avant de le relancer.
- **Tests** : 69 sur 69 en 683 s dans un clone neuf (second passage ; le premier avait 1 échec sur la forme d'une citation).
- **Prochaine action** : PR, fusion, tag `v2`, puis fusionner `main` dans `etape3`.
- **Fin de l'étape 2** : PR n° 2 fusionnée, tag `v2`.

## Étape 3 : agent, MCP et approbation (branche etape3)

- **Fait** : serveur MCP fictif, graphe avec `interrupt()`, jetons, client MCP, boutons dans Streamlit, schéma Mermaid, rapport.
- **Preuve** : 16 tests en 2,5 s, et essai complet avec les vrais modèles (`docs/RAPPORT_ETAPE3.md`).
- **Tests** : 85 sur 85 en 697 s dans un clone neuf.
- **Prochaine action** : PR, fusion, tag `v3`, puis branche `etape4`.
- **Fin de l'étape 3** : PR n° 3 fusionnée, tag `v3`.

## Étape 4 : API, bot, sécurité, déploiement (branche etape4)

- **Fait** : API, bot, Docker Compose, 150 scénarios, documentation, versions, démonstration de 10 minutes, rapport final en brouillon.
- **Preuve** : 135 scénarios réussis sur 150 (134 après relecture) ; injections rejouées après correction, 19 sur 20.
- **Problèmes** : consignes recopiées et fausse source acceptée, tous deux corrigés. Build Docker non fait : moins de 8 Go libres.
- **Prochaine action** : suite complète dans un clone neuf, PR, fusion, tag `v4`, puis PDF du rapport final.
