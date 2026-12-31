# Plan de l'étape 2

Objectif : améliorer la recherche et la compréhension des images, et le **mesurer**. Rien de ce plan n'est encore réalisé. Les tailles de modèles sont des ordres de grandeur à vérifier avant tout téléchargement.

## Contraintes de la machine

- Apple M4, 16 Go de mémoire partagée, environ 15 Go de disque libre. Seuil d'arrêt : 5 Go libres.
- `qwen2.5vl:3b` occupe environ 10,5 Go une fois chargé, et `qwen3:8b` plusieurs gigaoctets. **Un seul gros modèle à la fois** : décharger avec `keep_alive: 0`, comme le fait déjà l'ingestion.
- Pas d'entraînement lourd sur cette machine.

## Ordre de travail

| N° | Tâche | Durée estimée | Critère de réussite |
| --- | --- | --- | --- |
| 1 | Jeu d'évaluation et métriques | 1 jour | nDCG@5 et MRR@10 calculés sur la version actuelle |
| 2 | Recherche hybride (vecteurs et mots-clés) | 1 jour | MRR@10 supérieur à la référence |
| 3 | Fusion texte et image | 1 jour | Meilleur nDCG@5 sur les questions de figures, sans perte sur le texte |
| 4 | Reranker | 1 à 2 jours | nDCG@5 en hausse, moins de 2 s ajoutées par question |
| 5 | Meilleur usage du VLM | 1 à 2 jours | Moins de descriptions fausses sur les 29 figures |
| 6 | Sorties Pydantic produites par le LLM | 1 jour | 100 % de sorties valides sur le jeu de test |

La mesure vient en premier : sans référence, on ne peut pas prouver un gain.

## 1. Évaluation

- **Données** : partir des 17 questions de l'article et des 12 du manuel, puis viser 60 questions, dont 20 en français et 10 sans réponse dans les documents.
- **Pertinence graduée** : 2 pour le passage qui contient la réponse, 1 pour un passage utile de la même page, 0 sinon. Le nDCG a besoin de ces degrés.
- **nDCG@5** : les bons passages sont-ils en tête ? **MRR@10** : à quel rang arrive le premier bon passage ?
- **Découpage** : 40 questions pour régler, 20 gardées de côté pour le résultat final.
- **Livrable** : `maintidoc/evaluation.py`, un tableau avant et après, et un résultat JSON par exécution.

Le top 5 actuel (12/12 et 16/17) est presque saturé. Il ne montrerait plus les progrès, d'où des questions plus difficiles et des métriques sensibles au rang.

## 2. Recherche hybride

- Ajouter une colonne `tsvector` et un index GIN dans PostgreSQL : aucun nouveau service, aucun modèle.
- Fusionner les deux classements par **RRF** (somme des `1 / (60 + rang)`).
- Bénéfice attendu : sigles, références et cas comme Q05 (`dmodel`), mal gérés par les vecteurs seuls.
- Garder le filtre `access_level` dans les **deux** requêtes.

## 3. Fusion texte et image

- Aujourd'hui, les scores mxbai et CLIP ne sont pas comparables : les additionner n'aurait pas de sens.
- Fusionner par rang (RRF) les résultats texte, description et image, puis dédoublonner par `image_id`.
- Avec une image et une question, lancer les deux recherches et fusionner.

## 4. Reranker

- Récupérer 20 passages, les reclasser avec un modèle de type cross-encoder, garder les 5 meilleurs.
- Candidat : `bge-reranker-v2-m3`, multilingue, environ 2,3 Go sur le disque. Repli : une version plus petite ou quantifiée.
- Mesurer la mémoire avec `qwen3:8b` chargé avant de l'activer par défaut. Le rendre optionnel dans `config.py`.
- Téléchargement à faire valider, car il dépasse 1 Go.

## 5. VLM

- Constats de l'étape 1 : plusieurs descriptions de photos fausses (tracteur vu comme une tondeuse, groupe de démarrage vu comme une petite voiture) et textes inventés. Compter ces erreurs sur les 29 figures pour avoir une référence.
- Pistes sans nouveau modèle : photo rendue à une résolution supérieure, légende et paragraphe voisin donnés en contexte, deux passages avec rejet en cas de désaccord.
- Photo ambiguë de l'utilisateur : si le meilleur score CLIP est faible, demander une précision au lieu de répondre.

## 6. Sorties Pydantic

- L'étape 1 calcule déjà `reponse`, `citations`, `incertitude` et `clarification_demandee` par le code, après la réponse.
- Étape 2 : demander ce format au LLM avec un schéma JSON (paramètre `format` d'Ollama), valider avec Pydantic, réessayer une fois en cas d'erreur, puis revenir au calcul actuel.
- Toute citation doit exister dans les sources récupérées, sinon elle est rejetée.

## Risques

| Risque | Réponse |
| --- | --- |
| Mémoire saturée, réponses lentes | Un seul gros modèle chargé, reranker facultatif |
| Disque plein | Contrôle avant chaque téléchargement, arrêt sous 5 Go |
| Réglages trop adaptés aux questions | 20 questions gardées pour la fin |
| Régression sur l'existant | Suite de tests complète avant chaque commit |
