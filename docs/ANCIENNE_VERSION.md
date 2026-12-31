# L'ancienne version (v0)

1. **Ce que c'était** : la première version de la partie 1, livrée le 26 novembre 2026. Elle reste consultable avec le tag [`v0-partie1-initiale`](https://github.com/ZAKii4/MaintiDoc/tree/v0-partie1-initiale).
2. **Comment elle marchait** : un agent LangChain à 4 outils, `bge-m3`, CLIP et PGVector, sur un seul document à la fois (*Attention Is All You Need*).
3. **Ce qui est repris** : l'outil `lire_page`, réécrit pour respecter les niveaux d'accès, et l'idée de fusionner les classements par rang (étape 2).
4. **Ce qui n'est pas repris** : le repli sur un RAG sans agent, la reconstruction des exposants dans les tableaux, `docker-compose.yml` et `scripts/evaluate.py`.
5. **Pourquoi la remplacer** : la nouvelle version ajoute un vrai manuel de maintenance, les schémas vectoriels, les droits d'accès, une indexation sans perte en cas de panne et des tests d'injection.
