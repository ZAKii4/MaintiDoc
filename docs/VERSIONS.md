# Versions

Fichier produit par `uv run python -m scripts.versions`.

## Modèles

| Rôle | Modèle | Version |
| --- | --- | --- |
| Réponse | `qwen3:8b` (Ollama) | `500a1f067a9f` |
| Vision | `qwen2.5vl:3b` (Ollama) | `fb90415cde1e` |
| Embeddings de texte | `bge-m3` (Ollama) | `790764642607` |
| Embeddings d'images | `ViT-B-32` (open_clip) | `laion2b_s34b_b79k` |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `1427fd652930` |

## Prompts

Les 12 premiers caractères du SHA-256 de chaque prompt. Le texte est dans le code.

| Prompt | Empreinte |
| --- | --- |
| Agent (système) | `76c50a49c359` |
| Traduction de la requête | `8e965ae83cdb` |
| Reformulation avec la question précédente | `e08e58b385b6` |
| Étiquettes d'une figure | `0e35eeda1dd5` |
| Description d'une photo | `1c2c4eb4f081` |
| Nom d'un équipement | `0fee00bc9286` |
| Brouillon de ticket | `6e0ada354efa` |
| Paires synthétiques | `a006aa152d99` |

## Dépendances directes

Les versions de toutes les dépendances sont figées dans `uv.lock`.

| Paquet | Version |
| --- | --- |
| fastapi | 0.170.9 |
| httpx | 0.28.1 |
| langchain | 1.5.2 |
| langchain-core | 1.8.5 |
| langchain-mcp-adapters | 0.3.2 |
| langchain-ollama | 1.2.0 |
| langgraph | 1.2.24 |
| llama-index-core | 0.14.26 |
| llama-index-embeddings-ollama | 0.11.0 |
| llama-index-readers-file | 0.8.0 |
| llama-index-vector-stores-postgres | 0.10.0 |
| mcp | 1.30.0 |
| numpy | 2.4.6 |
| ollama | 0.6.3 |
| open-clip-torch | 4.2.2 |
| pgvector | 0.5.1 |
| pillow | 13.0.0 |
| psycopg | 3.3.10 |
| pymupdf | 2.2 |
| pytest | 9.2.0 |
| python-dotenv | 1.2.4 |
| python-multipart | 0.0.34 |
| python-telegram-bot | 22.8 |
| sqlalchemy | 2.0.59 |
| streamlit | 1.68.0 |
| torch | 2.15.0 |
| transformers | 5.27.1 |
| uvicorn | 0.54.0 |
