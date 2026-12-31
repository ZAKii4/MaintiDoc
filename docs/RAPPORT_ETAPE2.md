# Étape 2 : multimodalité et reranker

Module du Pr. Youssfi, EMSI, 5IIR. Mesures du 31 décembre 2026, sur un Mac M4 de 16 Go.

Tous les chiffres sont des résultats observés sur de petits jeux de questions. Ce ne sont pas des garanties.

## En bref

- **bge-m3 remplace mxbai**. Pour une question en français sans traduction, le bon passage est dans les 5 premiers 27 fois sur 30, au lieu de 18.
- **Les figures** se trouvent mieux en réunissant CLIP et les descriptions : MRR@10 de 0,813, contre 0,523 avec CLIP et une question en français.
- **Le reranker public apporte un petit gain**. Notre version adaptée ne fait mieux que sur les questions synthétiques : elle n'est pas activée par défaut.
- **L'analyse de photo demande souvent une précision**. C'est voulu : le petit modèle de vision se trompe souvent de nom.

## 1. Jeux de mesure

| Jeu | Taille | Origine |
| --- | --- | --- |
| Questions de texte | 30, en français et en anglais | Écrites à la main (17 sur l'article, 13 sur le manuel) |
| Questions de figures | 24 | Écrites à la main |
| Questions de périmètre | 29, dont 13 hors sujet | Écrites à la main |
| Paires question et passage | 1 114 (765 entraînement, 196 validation, 153 test) | **Synthétiques**, écrites par `qwen3:8b` |

MRR@10 : moyenne de 1 divisé par le rang du premier bon passage. nDCG@5 : qualité de l'ordre des 5 premiers.

## 2. Embeddings de texte

Recherche seule, sans traduction ni reranker, sur les mêmes 191 passages.

| Modèle | Langue | Rang 1 | Top 5 | MRR@10 |
| --- | --- | --- | --- | --- |
| mxbai-embed-large | français | 13/30 | 18/30 | 0,510 |
| bge-m3 | français | 24/30 | **27/30** | **0,852** |
| mxbai-embed-large | anglais | 23/30 | 29/30 | 0,852 |
| bge-m3 | anglais | 26/30 | 29/30 | **0,915** |

Dans la chaîne complète, la traduction de la question comblait déjà presque tout l'écart en français.

## 3. Figures

| Méthode | Rang 1 | Top 3 | MRR@10 |
| --- | --- | --- | --- |
| CLIP, question en français | 9/24 | 14/24 | 0,523 |
| CLIP, question traduite | 13/24 | 17/24 | 0,671 |
| Descriptions indexées | 13/24 | 21/24 | 0,731 |
| CLIP et descriptions réunis | **17/24** | **22/24** | **0,813** |

L'encodeur CLIP multilingue demandait plus de 1 Go avec le modèle d'images assorti : la question est donc traduite (décision D20).

## 4. Fusion et reranker

Texte, tableaux et figures sont réunis par rang (Reciprocal Rank Fusion), puis 20 candidats sont relus par le reranker.

| Jeu | Mesure | Sans reranker | Initial | Adapté |
| --- | --- | --- | --- | --- |
| Écrit à la main (60) | nDCG@5 | 0,824 | **0,888** | 0,845 |
| | MRR@10 | 0,883 | **0,899** | 0,868 |
| Synthétique, test (153) | nDCG@5 | 0,785 | 0,833 | **0,848** |
| | MRR@10 | 0,802 | 0,837 | **0,879** |

« Sans reranker » est le classement par similarité. La fusion par rang seule est bien plus mauvaise pour le texte (MRR@10 de 0,460) : elle sert seulement à réunir des candidats.

Chaîne complète de l'application, avec traduction, sur les 60 questions écrites à la main :

| Chaîne | MRR@10 français | MRR@10 anglais | Top 5 |
| --- | --- | --- | --- |
| Sans reranker | 0,864 | 0,915 | 57/60 |
| Reranker initial (**choisi**) | 0,898 | **0,942** | **59/60** |
| Reranker adapté | **0,943** | 0,917 | 58/60 |

Le reranker ajoute de 0,2 à 0,5 s par question.

**Entraînement** : 4 époques, environ 34 minutes. La meilleure est la première (MRR@10 de validation de 0,862 à 0,900). Ensuite, le modèle surapprend. Détails dans [la carte du modèle](../models/reranker-maintidoc.md).

## 5. Jeu synthétique

- **Contrôles automatiques** : la citation doit être mot pour mot dans le passage, la page doit exister, et les doublons et questions vagues sont retirés. 124 questions ont été rejetées (78 vagues, 37 sans citation exacte, 9 doublons).
- **Fuites** : une page appartient à un seul jeu.
- **Limites** : le même LLM écrit l'entraînement et le test. Certaines questions restent maladroites.

## 6. Analyse de photo

L'application répond avec des sources, ou demande une précision. La décision est prise par le code : netteté calculée, puis accord entre le nom donné par `qwen2.5vl:3b` et les figures trouvées par CLIP.

Photos **synthétiques**, faites à partir de 11 figures du manuel :

| Photo | Reconnue | Nom approximatif | Précision demandée | Erreur |
| --- | --- | --- | --- | --- |
| Recadrée, 6 figures de réglage | 3 | 0 | 3 | 0 |
| Recadrée, 5 figures nouvelles | 0 | 1 | 3 | 1 |
| Floue ou très floue (22) | 0 | 0 | 22 | 0 |

- **Erreur** : « control panel » pour un groupe électrique fixe.
- **Nom approximatif** : « hydraulic press » pour un groupe hydraulique. Le script le compte comme reconnu, car il contient « hydraulic » ; je le classe à part.
- Aucune vraie photo d'atelier n'a été testée.

## 7. Seuil hors sujet

Avec bge-m3, le seuil est de 0,45. Sur 89 questions, aucune des 76 valides n'est rejetée, et 1 hors sujet sur 13 passe (« Quel est le symbole chimique de l'or ? »). Le seuil a été choisi sur ces mêmes questions.

## 8. Tests

69 tests réussis sur 69 en 683 s, dans un clone neuf (16 écriture et agent, 43 lecture et règles, 10 avec les vrais modèles sur le manuel et les photos). Interface en HTTP 200.

Un premier passage avait donné 67 sur 68 : une réponse juste citait « page 9 » au lieu de « p. 9 ». Le code unifie maintenant la forme des citations. Le test n'a pas été modifié.

## 9. Refaire les mesures

```bash
uv run python -m maintidoc.reranker              # reranker initial
uv run python -m evaluation.comparer_embeddings
uv run python -m evaluation.evaluer_figures
uv run python -m evaluation.entrainer_reranker   # facultatif, environ 35 minutes
uv run python -m evaluation.evaluer_reranker
uv run python -m evaluation.evaluer_pipeline
uv run python -m evaluation.regler_seuil
uv run python -m evaluation.evaluer_photos
```

`comparer_embeddings` et `evaluer_pipeline` demandent aussi `ollama pull mxbai-embed-large`.
