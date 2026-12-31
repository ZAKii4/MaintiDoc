# Décisions prises en autonomie

Chaque entrée indique la décision, sa raison et, si besoin, ses limites.

## D1. Test d'absence (GPT-4, ROUGE) : liste fermée et zéro score

Le test accepte une liste fermée de formulations (« pas présente », « pas mentionné(e) », « ne figure pas », « n'est pas indiqué(e) »). En contrepartie, il refuse désormais tout nombre décimal ou pourcentage dans la réponse. Il est donc plus tolérant sur la phrase, et plus strict sur le fond.

## D2. Information absente : correction dans l'outil, pas dans le prompt

- **Problème** : à une question sur ROUGE, l'agent répondait par des scores BLEU.
- **Tentative 1, abandonnée** : durcir la règle dans le prompt système. Réponse pire (28.4 attribué à CNN/DailyMail), 3 échecs sur 3.
- **Tentative 2, retenue** : `search_document` compare les sigles et références de la question aux sources, et ajoute un avertissement s'ils n'y figurent pas. 3 passages verts sur 3.
- **Limite** : seuls les termes de type sigle ou référence (GPT-4, HX-500) sont contrôlés, pas les mots ordinaires.

## D3. Interface : vérifier les services avant d'interroger l'agent

Les outils de l'agent renvoient leurs erreurs au LLM. Si PostgreSQL ou un modèle manque, celui-ci répondrait à tort que l'information est absente. `app.py` contrôle donc PostgreSQL, Ollama et les modèles avant chaque action, et de nouveau quand une recherche ne ramène aucune source.
