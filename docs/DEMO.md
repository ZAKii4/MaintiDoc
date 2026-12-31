# Démonstration de MaintiDoc (5 minutes)

## Avant de commencer (10 minutes avant)

```bash
brew services start postgresql@17
open -a Ollama
uv run streamlit run maintidoc/app.py --server.address localhost
```

1. Ouvre <http://localhost:8501>. La barre latérale doit afficher 2 documents, 152 fragments de texte, 7 tableaux et 32 images.
2. Vérifie le reranker : `ls models/mmarco-mMiniLMv2`. S'il manque : `uv run python -m maintidoc.reranker`.
   Pose ensuite une question au hasard, pour charger le modèle en mémoire. La première réponse est plus lente.
3. Clique sur « Nouvelle conversation ».
4. Ferme les applications lourdes : `qwen3:8b` a besoin de plusieurs gigaoctets de mémoire.
5. Prépare la figure 1-11 (points d'amarrage) sur le Bureau :

```bash
cp maintidoc/data/images/40522817a3b8e01d/page_010_figure_2.png ~/Desktop/figure.png
```

## Déroulé

Une réponse prend environ 15 à 25 secondes. Profites-en pour commenter.

| Temps | Action | Ce que tu dis | Résultat attendu |
| --- | --- | --- | --- |
| 0:00 à 0:40 | Montre l'accueil, ouvre « Documents indexés » | Le manuel de la FAA est réservé aux techniciens, l'article est public. Tout tourne en local. | 2 documents |
| 0:40 à 1:40 | « Que faut-il faire en cas de hot start d'un moteur à turbine ? », puis ouvre « Sources » | L'agent cherche d'abord, puis répond. Chaque fait a sa page. | Couper immédiatement le carburant, p. 17 |
| 1:40 à 2:30 | « Que signifie un signal lumineux blanc clignotant pour un avion qui roule au sol ? » | La réponse vient d'un tableau, indexé ligne par ligne. | Retour au point de départ, p. 21 |
| 2:30 à 3:30 | Joins `figure.png` avec « + », puis : « Que montre cette figure du manuel ? » | CLIP retrouve la figure à partir de l'image seule. | Points de fixation, figure 1-11, p. 10 |
| 3:30 à 4:10 | « Quel est le couple de serrage des boulons d'hélice du Cessna 172 d'après le manuel ? » | Si l'information manque, l'agent le dit et n'invente rien. | « Cette information n'est pas présente dans le document. » |
| 4:10 à 4:40 | Dans un terminal : `brew services stop postgresql@17`, puis pose une question | Une panne donne un message clair et la commande à lancer. | « PostgreSQL ne répond pas » |
| 4:40 à 5:00 | `brew services start postgresql@17`, recharge la page | Conclusion : 6 exigences couvertes, tests automatiques, suite prévue. | Les statistiques reviennent |

## Si quelque chose échoue

| Problème | Solution |
| --- | --- |
| Réponse trop lente (plus de 40 s) | Montre la capture correspondante dans `docs/` et continue. |
| « Ollama ne répond pas » | `open -a Ollama`, attends 5 secondes, repose la question. |
| « PostgreSQL ne répond pas » en dehors de l'étape prévue | `brew services start postgresql@17`, puis recharge la page. |
| Base vide | Clique sur « Indexer » (environ 2 minutes), et montre la progression. |
| Réponse inattendue | Ouvre « Sources » : la bonne page doit y être. Explique que le modèle reformule, mais que la source fait foi. |
| Plus rien ne marche | Captures 01 à 07, puis `RAPPORT.md`. |

## Questions probables

- **Pourquoi PGVector et non Qdrant ?** L'énoncé de la première partie l'impose. Tout l'accès aux vecteurs passe par `retrieval.py`, donc on pourra changer.
- **Comment l'accès est-il contrôlé ?** Par un filtre SQL sur `access_level`, avant que le LLM ne voie quoi que ce soit.
- **Et si un PDF contient une instruction piégée ?** Les passages sont balisés comme des données, et un test vérifie que l'agent n'obéit pas.
