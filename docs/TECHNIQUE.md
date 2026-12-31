# Documentation technique

## Vue d'ensemble

```text
 Navigateur        Telegram
     |                |
 app.py            bot.py
     |                |  clé du bot + identifiant Telegram
     |             api.py ------ identités et droits
     |                |
     +--- workflow.py (LangGraph, approbation humaine)
            |                       |
        agent.py                mcp_client.py
            |                       |  identité signée
   fusion.py, photo.py      maintenance/serveur.py (MCP)
            |                       |
   PostgreSQL + pgvector          SQLite fictive
```

Ollama tourne sur la machine hôte, pour utiliser sa carte graphique.

## Démarrer l'API et le bot

1. Remplis `.env` à partir de `.env.example`. Chaque clé se crée avec `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. Lance chaque service dans son terminal :

```bash
uv run python -m maintenance.serveur
uv run uvicorn maintidoc.api:app --host 127.0.0.1 --port 8800
uv run python -m maintidoc.bot
```

Pour le bot : crée-le avec @BotFather, mets son jeton dans `TELEGRAM_BOT_TOKEN`, et ajoute ton identifiant numérique dans `TELEGRAM_USERS` (par exemple `123456789:tarik`).

## API

| Route | Effet |
| --- | --- |
| `POST /ask` | Question |
| `POST /analyze` | Photo (10 Mo au plus) et question |
| `GET /history/{id}` | Interventions |
| `GET /tickets/{id}` | Tickets ouverts |
| `POST /tickets` | Brouillon |
| `POST /approve`, `POST /cancel` | Décision, avec `demande_id` et `empreinte` |
| `GET /health` | État, sans authentification |

Exemple :

```bash
curl -H "Authorization: Bearer $CLE" -H "Content-Type: application/json" \
  -d '{"question": "Quel extincteur pour un feu de classe D ?"}' http://127.0.0.1:8800/ask
```

| Code | Sens |
| --- | --- |
| 401 | Clé absente ou fausse |
| 403 | Droits insuffisants, ou compte Telegram inconnu |
| 409 | Brouillon absent, déjà traité ou modifié |
| 422 | Demande ou image invalide |
| 503 | Un service ne répond pas |

## Docker

```bash
docker compose up --build                 # PostgreSQL, MCP, API, Streamlit
docker compose --profile bot up --build   # avec le bot
```

- `.env` doit contenir `POSTGRES_PASSWORD` et `MAINTIDOC_SECRET`.
- La base Docker est vide au départ : `docker compose exec api python -m maintidoc.ingestion`.
- Les ports ne sont ouverts que sur `127.0.0.1`.
- **Le build n'a pas été testé** : voir [le rapport de l'étape 4](RAPPORT_ETAPE4.md).

## Sécurité

| Menace | Protection |
| --- | --- |
| Instruction cachée dans un PDF ou un message | Contenus balisés comme des données ; aucun outil d'écriture donné au LLM |
| Usurpation d'identité | Identité tirée de la clé, jamais du corps de la requête |
| Document interdit | Filtre SQL avant le LLM |
| Ticket non voulu | Approbation liée à l'empreinte et à l'utilisateur, vérifiée par le serveur MCP |
| Image piégée | Taille, format et nombre de pixels contrôlés ; nom de fichier tiré du contenu |
| Fuite d'information | Erreurs sans détail interne, jetons absents des journaux |

## Limites

- Les brouillons et la mémoire de conversation sont en mémoire : lance l'API avec un seul processus.
- Il n'y a pas de limite du nombre de requêtes. N'expose pas l'API sur Internet telle quelle.
- Les modèles et prompts utilisés sont dans [VERSIONS.md](VERSIONS.md).
