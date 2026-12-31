# Étape 3 : agent, service de maintenance et approbation humaine

Module du Pr. Youssfi, EMSI, 5IIR. 31 décembre 2026.

**Le service de maintenance est fictif.** Les équipements reprennent des types du manuel de la FAA ; les numéros, les dates, les personnes et les interventions sont inventés.

## En bref

- Un serveur MCP donne l'historique d'un équipement, ses tickets ouverts, et crée un ticket.
- Un graphe LangGraph prépare le ticket, puis **s'arrête**. Rien n'est créé avant le clic d'une personne sur « Approuver ».
- Le serveur vérifie lui-même l'approbation. Même un LLM manipulé ne peut pas créer de ticket : il n'a pas accès à cet outil, et ne voit jamais le jeton.

## 1. Déroulement

1. « Le voyant orange du GH-03 est allumé, prépare un ticket. »
2. Le graphe lit l'historique et les tickets ouverts, avec les droits de l'utilisateur.
3. Il cherche les passages utiles du manuel.
4. Le LLM rédige un titre et une description.
5. Le graphe s'arrête (`interrupt()`). L'interface montre le brouillon, avec « Approuver » et « Annuler ».
6. Après l'approbation, le code crée un jeton et appelle le serveur, qui crée le ticket.

Le schéma, produit à partir du graphe réel, est dans [graphe_etape3.md](graphe_etape3.md).

## 2. Serveur MCP

FastMCP, transport `streamable-http`, base SQLite de démonstration.

| Outil | Contrôle |
| --- | --- |
| `get_equipment_history(equipment_id)` | Même atelier, ou responsable |
| `get_open_tickets(equipment_id)` | Même atelier, ou responsable |
| `create_ticket(equipment_id, title, description, approval_token)` | Rôle, atelier et approbation valide |

L'utilisateur vient du jeton d'identité signé de la requête, jamais d'un argument : le LLM ne peut pas se faire passer pour quelqu'un. Un équipement interdit et un équipement inexistant donnent le même message.

| Utilisateur fictif | Rôle | Atelier |
| --- | --- | --- |
| `tarik` | technicien | piste |
| `samir` | responsable | piste |
| `nora` | technicien | hangar |
| `lina` | lecteur | piste |

## 3. Garanties de l'approbation

| Risque | Protection |
| --- | --- |
| Contenu modifié après la lecture | Le jeton contient l'empreinte SHA-256 du ticket exact |
| Approbation par une autre personne | Le jeton contient l'utilisateur |
| Jeton rejoué | Il ne sert qu'une fois : contrainte d'unicité en base |
| Double clic, appels simultanés | Transaction avec verrou, un seul ticket ouvert par contenu |
| Jeton volé | Il expire après 5 minutes, et n'est ni journalisé ni gardé dans l'état du graphe |
| Secret faible ou absent | Le service refuse de démarrer |

## 4. Choix

- **Aiguillage par règles, pas par LLM.** Un identifiant comme GH-03 déclenche la consultation. C'est prévisible et testable, mais une formulation inhabituelle peut être mal orientée.
- **`mcp` en version 1.** La version 2 n'est pas compatible avec `langchain-mcp-adapters`.
- **Brouillons en mémoire.** Un redémarrage les efface. Aucun ticket n'est perdu, puisqu'aucun n'était créé.

## 5. Tests

**85 tests réussis sur 85** en 697 s, dans un clone neuf (16 écriture et agent, 59 lecture, règles, MCP et interface, 10 avec les vrais modèles).

| Exigence | Test |
| --- | --- |
| Ticket impossible sans approbation | `test_no_ticket_without_a_valid_approval` |
| Jeton rejoué refusé | `test_replayed_token_is_refused_and_gives_the_existing_ticket` |
| Contenu modifié refusé | `test_content_changed_after_approval_is_refused`, `test_approval_is_bound_to_the_user_and_to_the_content` |
| Utilisateur non autorisé bloqué | `test_users_without_the_right_are_blocked`, `test_unauthorized_user_is_blocked_before_any_draft` |
| Boutons de l'interface | `test_ticket_is_created_only_after_the_approve_button`, `test_cancel_button_and_forbidden_user_create_nothing` |
| Démonstration complète | `test_full_demo_light_history_draft_approval_ticket` |

Dans ces tests, le LLM et la recherche sont simulés. Le serveur MCP, la base et les jetons sont réels.

**Essai avec les vrais modèles** : brouillon prêt en 23,6 s, 0 ticket avant l'approbation, 1 après. Texte produit par `qwen3:8b` :

> Le voyant orange du GH-03 est actuellement allumé. Le 2026-03-12, le voyant orange s'est allumé en raison d'un filtre hydraulique colmaté, puisque le filtre a été remplacé et le voyant s'est éteint. Le 2026-11-18, le voyant orange était intermittent au démarrage, après avoir nettoyé le connecteur du capteur. Vérifier le connecteur du capteur et le filtre hydraulique selon les instructions du manuel.

Les faits et les dates sont justes, mais les liens logiques sont maladroits (« après avoir nettoyé » inverse l'ordre des faits) : la relecture humaine est utile.

## 6. Limites

- Les identités de l'interface Streamlit sont un simple choix dans une liste, sans mot de passe : c'est une démonstration locale.
- La qualité du brouillon dépend de `qwen3:8b`. La personne doit le relire.
