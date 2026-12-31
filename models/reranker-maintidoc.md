# Carte du modèle : reranker-maintidoc

| | |
| --- | --- |
| Version | 1, 31 décembre 2026 |
| Départ | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, révision `1427fd652930e4ba29e8149678df786c240d8825`, licence Apache 2.0 |
| Tâche | Donner une note de 0 à 1 à un couple question et passage, en français ou en anglais |
| Taille | 465 Mo, non suivi par Git |
| Usage | `MAINTIDOC_RERANKER=adapte`. Le modèle par défaut est `initial` (décision D25) |

## Données

1 114 paires **synthétiques**, écrites par `qwen3:8b` à partir des deux documents indexés, puis vérifiées par le code : 765 pour l'entraînement, 196 pour la validation, 153 pour le test. La séparation se fait par page.

## Entraînement

Commande : `uv run python -m evaluation.entrainer_reranker`. 4 époques, 5 mauvais passages par question, taux de 3e-5, table des mots gelée, graine 20261231. Environ 34 minutes sur un Mac M4 de 16 Go. L'époque gardée est la 1, la meilleure sur la validation (MRR@10 de 0,900, contre 0,862 au départ). Ensuite, la perte baisse mais la validation se dégrade : le modèle surapprend.

## Résultats observés

| Jeu | Mesure | Similarité seule | Initial | Adapté |
| --- | --- | --- | --- | --- |
| Synthétique, test (153) | nDCG@5 | 0,785 | 0,833 | **0,848** |
| | MRR@10 | 0,802 | 0,837 | **0,879** |
| Écrit à la main (60) | nDCG@5 | 0,824 | **0,888** | 0,845 |
| | MRR@10 | 0,883 | **0,899** | 0,868 |

## Limites

- Le gain n'apparaît pas sur les questions écrites à la main. Le modèle a peut-être appris le style du LLM.
- Il ne connaît que deux documents. Son intérêt sur un autre manuel n'est pas mesuré.
- Ses notes séparent mal les questions hors sujet : le seuil de pertinence repose sur la similarité.
