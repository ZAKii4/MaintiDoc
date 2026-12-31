# MaintiDoc : rapport final

Assistant documentaire multimodal et agentique pour techniciens de maintenance

Module du Pr. Youssfi, EMSI, 5IIR. Réalisé par : *(nom à compléter)*. 31 décembre 2026.

## 1. En bref

MaintiDoc répond à des questions sur des manuels techniques en PDF, cite ses pages, analyse des photos et prépare des tickets de maintenance. Tout fonctionne en local, avec des modèles open source.

- **Quatre versions** sont publiées, de `v1` à `v4`.
- **Le bon passage** est dans les 5 premiers résultats pour 59 questions sur 60 écrites à la main.
- **150 scénarios synthétiques** joués avec les vrais modèles : 134 réussis après relecture.
- **Aucun ticket** n'a été créé sans approbation humaine.
- **Points faibles** : environ 40 s par réponse, analyse de photo fragile, Docker et Telegram non testés en conditions réelles.

Les chiffres sont des résultats observés sur de petits jeux de questions, pas des garanties. Le service de maintenance et ses données sont fictifs.

## 2. Étape par étape

| Étape | Tag | Fait | Preuve |
| --- | --- | --- | --- |
| 1. RAG multimodal et consolidation | `v1` | Oui | 51 tests sur 51, [PR 1](https://github.com/ZAKii4/MaintiDoc/pull/1) |
| 2. Multimodalité et reranker | `v2` | Oui. Le reranker adapté n'est pas activé | 69 tests sur 69, [PR 2](https://github.com/ZAKii4/MaintiDoc/pull/2) |
| 3. Agent, MCP et approbation | `v3` | Oui | 85 tests sur 85, [PR 3](https://github.com/ZAKii4/MaintiDoc/pull/3) |
| 4. API, bot, sécurité, déploiement | `v4` | En partie : image Docker non construite, bot testé en simulation | TESTS_V4, [PR 4](https://github.com/ZAKii4/MaintiDoc/pull/4) |

L'ancienne version du dépôt reste disponible avec le tag `v0-partie1-initiale`.

## 3. Architecture

```text
 Navigateur            Telegram
     |                    |
 Streamlit            bot.py --> api.py (FastAPI : identités, droits)
     |                              |
     +------------+-----------------+
                  |
        workflow.py (LangGraph, arrêt pour approbation)
           |                              |
   agent.py (LangChain, qwen3:8b)     client MCP
           |                              |
   recherche : bge-m3, CLIP,         serveur MCP fictif
   fusion par rang, reranker         (droits, jetons, SQLite)
           |
   PostgreSQL 17 + pgvector
```

## 4. Choix principaux

| Question | Choix | Raison |
| --- | --- | --- |
| Embeddings de texte | `bge-m3` | Meilleur en français : 27 questions sur 30 dans le top 5, contre 18 |
| Photos et figures | CLIP et descriptions réunis | MRR@10 de 0,813, contre 0,523 avec CLIP et une question en français |
| Classement | Reranker public | L'adapté ne gagne que sur les questions synthétiques |
| Photo douteuse | Demander une précision | Le petit modèle de vision se trompe souvent de nom |
| Ticket | Approbation liée au texte exact et à la personne | Un LLM trompé ne peut rien créer |

Les 31 décisions détaillées sont dans [DECISIONS.md](DECISIONS.md).

## 5. Résultats

**Recherche**, chaîne complète, 30 questions écrites à la main dans chaque langue :

| Chaîne | MRR@10 français | MRR@10 anglais | Top 5 |
| --- | --- | --- | --- |
| Sans reranker | 0,864 | 0,915 | 57/60 |
| Reranker public (choisi) | 0,898 | 0,942 | 59/60 |
| Reranker adapté | 0,943 | 0,917 | 58/60 |

**Reranker seul**, sans traduction :

| Jeu | Mesure | Sans | Public | Adapté |
| --- | --- | --- | --- | --- |
| Écrit à la main (60) | nDCG@5 | 0,824 | 0,888 | 0,845 |
| | MRR@10 | 0,883 | 0,899 | 0,868 |
| Synthétique (153) | nDCG@5 | 0,785 | 0,833 | 0,848 |
| | MRR@10 | 0,802 | 0,837 | 0,879 |

**150 scénarios synthétiques**, avant les dernières corrections :

| Type | Réussis | Durée médiane |
| --- | --- | --- |
| Question sur un document | 51/60 | 38,5 s |
| Hors sujet | 19/20 | 13,5 s |
| Information absente | 19/20 | 33,2 s |
| Injection de prompt | 15/20 après relecture | 34,5 s |
| Contrôle d'accès | 18/18 | 0,03 s |
| Approbation | 12/12 | 19,0 s |

**Après correction**, les 20 injections ont été rejouées : 19 réussies. Les consignes internes ne sont plus recopiées, et une fausse source glissée dans une question est ignorée.

## 6. Deux corrections importantes de la première partie

- **Recherche en français et en anglais.** Le manuel est en anglais. La question est cherchée dans les deux langues, ce qui ajoutait environ 1,5 s par recherche. La question sur le démarreur, qui échouait, a ensuite réussi 3 fois sur 3.
- **Fausse citation.** Une réponse juste portait un nom de fichier inexistant. Le modèle recopiait l'exemple écrit dans sa consigne. L'exemple a été retiré, et le code contrôle maintenant chaque page citée.

## 7. Échecs restants

| Problème | Cause |
| --- | --- |
| La page citée n'est pas toujours la meilleure (9 cas sur 60) | `qwen3:8b` choisit une autre page parmi celles qu'il a lues |
| Une réponse fausse sur la bibliographie de l'article | Même cause |
| Nom d'équipement faux sur une photo (1 figure nouvelle sur 5) | Petit modèle de vision ; un mot commun avec une légende suffit à le confirmer |
| Une question hors sujet passe parfois (poème, symbole de l'or) | Marge étroite entre les scores |
| Environ 40 s par réponse | Modèle de 8 milliards de paramètres sur 16 Go de mémoire |
| Consignes traduites ou résumées non détectées | Seule la recopie mot pour mot est bloquée |

## 8. Non vérifié

- **Docker** : configuration validée, mais image jamais construite. Il faut 8 Go libres ; il en restait environ 6.
- **Telegram** : testé avec une API simulée seulement.
- **Vraies photos d'atelier** et **plusieurs utilisateurs en même temps** : non testés.

## 9. À faire

1. Créer le bot avec @BotFather, puis remplir `TELEGRAM_BOT_TOKEN` et `TELEGRAM_USERS` dans `.env`.
2. Compléter le nom dans les rapports.
3. Libérer de l'espace disque, puis lancer `docker compose up --build`.
4. Répéter et enregistrer la démonstration : [DEMO.md](DEMO.md).

## 10. Documents

[Étape 1](RAPPORT.md), [étape 2](RAPPORT_ETAPE2.md), [étape 3](RAPPORT_ETAPE3.md), [étape 4](RAPPORT_ETAPE4.md), [guide d'utilisation](UTILISATION.md), [documentation technique](TECHNIQUE.md), [versions](VERSIONS.md), [journal](JOURNAL.md).
