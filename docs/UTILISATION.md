# Utiliser MaintiDoc

MaintiDoc aide à trouver une information dans les manuels indexés. Il ne remplace ni le manuel du constructeur, ni un technicien habilité.

## Dans le navigateur

1. Ouvre <http://localhost:8501>.
2. Choisis l'utilisateur de démonstration dans la barre latérale.
3. Pose ta question en français ou en anglais. Ouvre « Sources » pour lire le passage d'origine.
4. Pour une photo, joins-la avec « + ». Si elle n'est pas claire, MaintiDoc te demande de quel équipement il s'agit.

| Je veux | J'écris |
| --- | --- |
| Une procédure | « Que faut-il faire en cas de hot start ? » |
| L'historique d'un équipement | « Quel est l'historique du GH-03 ? » |
| Un ticket | « Le voyant orange du GH-03 est allumé, prépare un ticket. » |

Le ticket n'est créé qu'après « Approuver ». Relis toujours le brouillon : il est écrit par une IA.

## Dans Telegram

| Commande | Effet |
| --- | --- |
| `/start` | Aide |
| `/ask <question>` | Pose une question ; un message sans commande marche aussi |
| `/analyze` | À mettre en légende d'une photo |
| `/history GH-03` | Interventions passées |
| `/tickets GH-03` | Tickets ouverts |
| `/create_ticket GH-03 <problème>` | Prépare un brouillon, avec deux boutons |
| `/approve`, `/cancel` | Décide du dernier brouillon |

Le bot ne répond qu'en conversation privée, et seulement aux comptes déclarés.

## Lire une réponse

| Indication | Sens |
| --- | --- |
| Incertitude faible | Toutes les pages citées sont dans les sources |
| Incertitude moyenne | Une partie des pages citées n'a pas pu être vérifiée |
| Incertitude élevée | Aucune page vérifiée, ou information absente |
| « (référence non vérifiée) » | Le modèle a cité une page qu'il n'avait pas lue |

Une citation vérifiée prouve que la page a été lue, pas que la phrase est exacte.
