# Démonstration de MaintiDoc (10 minutes)

Elle couvre les quatre versions : questions sur les documents (V1), photos et reranker (V2), ticket avec approbation (V3), API et bot (V4).

## Avant de commencer (15 minutes avant)

Il faut `.env` avec `MAINTIDOC_SECRET` : voir le README. Pour l'API et le bot, voir [la documentation technique](TECHNIQUE.md).

```bash
brew services start postgresql@17
open -a Ollama
uv run python -m maintidoc.reranker          # une seule fois
uv run python -m maintenance.serveur         # terminal 1
uv run streamlit run maintidoc/app.py --server.address localhost   # terminal 2
uv run uvicorn maintidoc.api:app --host 127.0.0.1 --port 8800       # terminal 3
uv run python -m maintidoc.bot               # terminal 4, si le bot est créé
```

1. Ouvre <http://localhost:8501>. La barre latérale doit afficher 2 documents, 152 fragments de texte, 7 tableaux et 32 images.
2. Pose une question au hasard, pour charger les modèles, puis clique sur « Nouvelle conversation ».
3. Ferme les applications lourdes. Garde plusieurs gigaoctets de disque libres : le modèle de vision en utilise en mémoire virtuelle.
4. Prépare deux images sur le Bureau : une figure du manuel, et une photo floue.

```bash
cp maintidoc/data/images/40522817a3b8e01d/page_010_figure_2.png ~/Desktop/figure.png
uv run python -c "from PIL import Image; import os; d=os.path.expanduser('~/Desktop/'); Image.open(d+'figure.png').convert('RGB').resize((12,12)).resize((400,400)).save(d+'floue.png')"
```

## Déroulé

Compte environ 40 secondes par réponse. Parle pendant ce temps.

| Temps | Action | Ce que tu dis | Résultat attendu |
| --- | --- | --- | --- |
| 0:00 | Montre l'accueil et « Documents indexés » | Un technicien cherche dans un manuel. Tout est local. | 2 documents |
| 0:40 | **V1** « Que faut-il faire en cas de hot start d'un moteur à turbine ? », puis « Sources » | L'agent cherche, puis répond. Chaque page citée est contrôlée. | Couper le carburant, p. 17 |
| 2:00 | « Quel est le couple de serrage des boulons d'hélice du Cessna 172 d'après le manuel ? » | Si l'information manque, il le dit. | « Cette information n'est pas présente dans le document. » |
| 3:00 | **V2** Joins `figure.png` : « Que montre cette figure ? » | CLIP retrouve la figure à partir de l'image. | Points d'amarrage, figure 1-11, p. 10 |
| 4:10 | Joins `floue.png` : « Quel est cet équipement ? » | Le code mesure la netteté : il demande au lieu d'inventer. | Une demande de précision, immédiate |
| 4:40 | **V3** Utilisateur Tarik : « Le voyant orange du GH-03 est allumé, prépare un ticket. » | L'historique vient d'un serveur MCP. Les données sont fictives. | Un brouillon, avec deux boutons |
| 5:40 | Lis le brouillon, clique sur « Approuver » | L'approbation est liée à ce texte exact et à cette personne. | « Ticket n° … créé » |
| 6:20 | Choisis Nora, redemande le même ticket | Le serveur vérifie les droits, pas l'interface. | Accès refusé |
| 7:00 | **V4** Dans Telegram : `/history GH-03`, puis `/create_ticket GH-03 le voyant orange reste allumé`, puis le bouton « Annuler » | Le bot ne décide de rien : il appelle l'API. | Historique, brouillon, annulation |
| 8:20 | Sans bot : ouvre <http://127.0.0.1:8800/docs> et montre les routes | Même contrôle des droits pour tous les clients. | Liste des routes |
| 8:50 | Montre les tableaux de `RAPPORT_ETAPE2.md` et `RAPPORT_ETAPE4.md` | Le reranker adapté n'a pas battu l'original sur nos questions : je ne l'ai pas activé. | Chiffres et échecs |
| 9:40 | Conclusion | Quatre versions, des tests automatiques, des limites connues. | |

## Si quelque chose échoue

| Problème | Solution |
| --- | --- |
| Réponse trop lente (plus d'une minute) | Montre une capture de `docs/` et continue. |
| « Ollama ne répond pas » | `open -a Ollama`, attends 5 secondes, repose la question. |
| « PostgreSQL ne répond pas » | `brew services start postgresql@17`, puis recharge la page. |
| « Le service de maintenance fictif ne répond pas » | Relance le terminal 1. |
| Un ticket identique est déjà ouvert | C'est la protection contre les doublons : montre-la, ou change la phrase. |
| Le bot ne répond pas | Vérifie `TELEGRAM_USERS`, et passe par la page des routes. |
| Réponse inattendue | Ouvre « Sources » : la page fait foi. |

## Questions probables

- **Pourquoi PGVector et non Qdrant ?** L'énoncé de la première partie l'impose. Tout l'accès aux vecteurs passe par `retrieval.py`.
- **Et si un PDF contient une instruction piégée ?** Les passages sont balisés comme des données, et le LLM n'a aucun outil d'écriture.
- **Le LLM peut-il créer un ticket seul ?** Non. Il n'a pas accès à l'outil, et le serveur refuse tout appel sans jeton lié au contenu approuvé.
- **Le fine-tuning a-t-il servi ?** Il améliore les questions synthétiques, pas celles écrites à la main. C'est un résultat, pas un échec caché.
- **Pourquoi un petit modèle de vision ?** 16 Go de mémoire. Il se trompe souvent de nom : le code demande donc confirmation aux figures du manuel.
