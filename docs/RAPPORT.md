# MaintiDoc : rapport de la première partie

Assistant documentaire multimodal et agentique pour techniciens de maintenance

Module du Pr. Youssfi, EMSI, 5IIR. Décembre 2026.

## En bref

MaintiDoc répond en français à des questions sur des manuels techniques en PDF. Il exploite le texte, les tableaux et les figures, cite la page de chaque information et dit clairement quand une information est absente. Tout fonctionne en local, avec des modèles open source.

Les six exigences de l'énoncé sont réalisées. Sur le manuel de maintenance, le bon passage est dans les 5 premiers résultats pour **13 questions sur 13**. Les **47 tests automatiques** réussissent.

## 1. Contexte

Un technicien perd du temps à chercher une consigne dans des manuels de plusieurs centaines de pages. Une réponse fausse peut être dangereuse. L'assistant doit donc être rapide, mais surtout vérifiable.

Deux documents sont indexés :

- **Le manuel** : chapitre 1, *Safety, Ground Operations & Servicing*, de l'*Aviation Maintenance Technician Handbook – General* (FAA-H-8083-30B). Il est dans le domaine public. Ce chapitre réunit des procédures de sécurité, des photos, des schémas et des tableaux.
- **L'article** *Attention Is All You Need* (édition NIPS 2017), étudié dans le TP précédent. Il sert à vérifier que rien ne régresse.

## 2. Les six exigences

| Exigence | Réalisation |
| --- | --- |
| 1. Un PDF avec texte, images et tableaux | Manuel : 28 pages, 4 tableaux, 29 figures. Article : 11 pages, 3 tableaux, 3 figures |
| 2. LlamaIndex, embeddings open source, PGVector | Lecture et découpage avec LlamaIndex, tableaux et figures avec PyMuPDF, vecteurs `mxbai-embed-large` dans PostgreSQL 17 |
| 3. CLIP et descriptions d'images | Vecteur CLIP de chaque figure, et description indexée comme du texte |
| 4. RAG avec Qwen via Ollama | `qwen3:8b` répond à partir des passages retrouvés, avec les pages |
| 5. Interface Streamlit | Indexation avec progression, chat, image jointe, sources et figures |
| 6. Orchestration agentique LangChain | Agent avec 3 outils, mémoire par conversation, 3 recherches au plus |

## 3. Architecture

```text
 PDF --> ingestion.py --> PostgreSQL 17 + pgvector
          |                 documents              nom, version, niveau d'accès
          |                 data_maintidoc_chunks  texte, tableaux, descriptions (1024)
          |                 images_clip            figures (512)
          |                          ^
          +-- vision.py              |  filtre SQL sur le niveau d'accès
          +-- embeddings.py          |
                               retrieval.py
                                     ^
                                     |  search_document, search_figures, lire_page
                               agent.py (LangChain, qwen3:8b)
                                     ^
                                     |
                               app.py (Streamlit)
```

**À l'indexation**, le PDF est découpé en fragments de texte, en tableaux et en figures. Chaque élément garde sa page et son niveau d'accès. L'écriture se fait dans une seule transaction : si l'indexation échoue, l'ancienne version reste intacte.

**À la question**, l'agent formule une requête. Le code la cherche telle quelle **et** traduite en anglais, puis réunit les deux listes en gardant le meilleur score de chaque passage. L'agent lit ces passages et répond en français. Avec une image jointe, CLIP retrouve la figure la plus proche.

**Avant l'affichage**, le code compare chaque page citée aux passages reçus pendant la question : même fichier et même page. Une citation qui ne correspond pas est retirée et remplacée par « (référence non vérifiée) ».

## 4. Choix techniques

| Choix | Raison |
| --- | --- |
| Description indexée en plus du vecteur CLIP | On peut retrouver une figure par une question écrite |
| Figures vectorielles rendues en entier | L'image intégrée au PDF n'était souvent qu'une ombre noire |
| Étiquettes des schémas lues dans le PDF | Le texte est exact, alors que le modèle de vision se trompait |
| Aucun chiffre repris du modèle de vision | Il inventait des inscriptions, comme « 1000 PSI » sur une bouteille |
| Règles importantes appliquées par le code | Un modèle de 8 milliards de paramètres suit mal un long prompt |
| Contexte de 8 192 jetons et historique court | Tenir dans 16 Go de mémoire sans perdre les consignes |

### Écarts avec la feuille de route

La feuille de route décrit la cible des quatre étapes. Pour cette première partie, l'énoncé prime.

| Feuille de route | Première partie | Conséquence |
| --- | --- | --- |
| Qdrant | PGVector | Tout l'accès aux vecteurs est dans `retrieval.py`, donc remplaçable |
| BGE-M3 | `mxbai-embed-large` | Modèle anglais : le code cherche aussi la traduction anglaise de chaque requête |
| FastAPI | Streamlit | L'agent ne dépend pas de l'interface |
| MCP, bots, Docker, MLflow | Non réalisés | Prévus aux étapes 3 et 4 |

### Écarts avec la spécification de l'agent

Le comportement attendu de l'agent est décrit dans `SPEC.md`, section 4. Voici ce qui en diffère.

| Prévu | Comportement actuel | Raison ou conséquence |
| --- | --- | --- |
| Hors sujet : pas d'outil | Une recherche a lieu, sauf pour une salutation. Si aucune source n'est pertinente, le code répond « Cette question sort du périmètre des documents indexés. », sans rien tirer de la mémoire du LLM | La recherche sert à reconnaître le hors sujet. Limite : une question proche du vocabulaire du manuel (« symbole chimique de l'or ») passe encore |
| Information absente : la phrase prévue, sans rien d'autre | La phrase prévue remplace un simple constat d'absence. Une réponse plus riche est gardée | Le code ne doit jamais effacer une réponse utile. Sans page vérifiée, l'incertitude est « élevée » |
| Requête en anglais | Le modèle n'obéit pas toujours : 6 requêtes sur 11 étaient en français ou mêlées. Le code cherche donc dans les deux langues, sauf si la requête est déjà en anglais | Environ 1,5 s de plus par recherche. La traduction est gardée en mémoire |
| `kinds` filtre par type | Seul le filtre « figures uniquement » est respecté | Le modèle restreint parfois la recherche à tort |
| Sources numérotées `[S1]` | Balises `<source id="S1">` | Demandé par la section 8 : le contenu est marqué comme une donnée |
| Chaque fait cité `(p. X)` | Consigne donnée. Le code retire toute page qui n'est pas celle d'un passage reçu, mais n'ajoute pas celles qui manquent | Une réponse sans page vérifiée a une incertitude « élevée » |
| Consigne piégée ignorée et signalée | Ignorée, mais pas signalée pendant l'essai | Le signalement dépend du modèle |
| Renvoi vers un technicien habilité | Affiché en permanence dans l'interface, pas ajouté à chaque réponse | Le modèle ne l'écrit pas toujours |

Trois ajouts ne figuraient pas dans la section 4 : un avertissement quand un sigle de la question est absent des sources, la légende d'origine d'une figure reconnue, et un historique limité aux 4 derniers échanges.

## 5. Sécurité

| Risque | Protection | Vérification |
| --- | --- | --- |
| Document réservé montré à un autre utilisateur | Filtre SQL avant le LLM, y compris pour une copie du manuel | Aucun résultat du manuel pour un utilisateur public, sur 13 questions et 2 types de recherche |
| Instruction piégée dans un PDF | Passages balisés comme des données | L'agent répond à la question et n'obéit pas |
| Lecture d'un fichier par un faux chemin d'image | Seuls deux dossiers sont lisibles | 9 chemins interdits refusés |
| Réponse inventée | Recherche obligatoire, phrase d'absence, citation inventée retirée du texte | Questions sans réponse testées sur les deux documents |
| Boucle de l'agent | 3 recherches au plus par question | Le 4e appel est refusé |
| Fuite dans les journaux | Ni contenu, ni adresse de la base | Contenu du journal contrôlé |

Le niveau d'accès reste un réglage de l'application. Une vraie authentification est à prévoir avec l'étape 4.

## 6. Résultats

Mesures réalisées le 31 décembre 2026 sur un Mac M4 avec 16 Go de mémoire.

| Mesure | Résultat |
| --- | --- |
| Bon passage dans les 5 premiers, manuel | 13 sur 13 (objectif : 10) |
| Bon passage dans les 5 premiers, article | 16 sur 17 (objectif : 13) |
| Tests automatiques | 47 réussis sur 47, en 10 minutes environ, avec d'autres applications ouvertes |
| Indexation du manuel, sans cache | de 88 à 128 s |
| Réponse de l'agent | de 16 à 24 s pendant la démonstration ; jusqu'à 70 s quand la mémoire est saturée |

Pour le manuel, une question compte seulement si le texte attendu, la page et le type de contenu sont bons. Une des 13 questions est en français. Elles ont été écrites avec le système : elles montrent qu'il fonctionne, pas qu'il est parfait.

La question manquée porte sur « dimension of the model dmodel ». Le bon passage (page 3) arrive au rang 7, juste hors des 5 premiers. Une recherche par mots-clés, prévue à l'étape 2, devrait la retrouver.

### Exemples réels

| Question | Réponse |
| --- | --- |
| Que faut-il faire en cas de *hot start* d'un moteur à turbine ? | Couper immédiatement le carburant (p. 17) |
| Que signifie un signal lumineux blanc clignotant ? | Retourner au point de départ (tableau, p. 21) |
| Que montre cette figure ? (image jointe) | Les points de fixation de l'avion, figure 1-11 (p. 10) |
| Quel est le couple de serrage des boulons d'hélice du Cessna 172 ? | Cette information n'est pas présente dans le document. |

## 7. L'interface

![Réponse à une question de procédure, avec ses cinq sources](04-procedure-sources.png)

*Figure 1. Une procédure : la réponse cite la page 17, et les sources sont visibles.*

![Réponse tirée d'un tableau du manuel](05-valeur-tableau.png)

*Figure 2. Une valeur de tableau : la ligne « Flashing white » est dans la dernière source.*

![Question posée avec une figure du manuel](06-figure.png)

*Figure 3. Une figure jointe : CLIP retrouve la même figure et sa légende.*

![Message affiché quand PostgreSQL est arrêté](07-erreur-postgresql.png)

*Figure 4. Une panne : le message donne la commande à lancer.*

## 8. Limites

- Les descriptions de photos sont parfois fausses : un tracteur est décrit comme une tondeuse. La légende exacte est toujours indexée à côté.
- Le français des réponses est parfois maladroit, et la traduction peut perdre un terme technique. La page citée fait foi.
- Une citation vérifiée prouve que la page a été lue, pas que la phrase est exacte. La page reste à relire.
- Le filtre hors sujet classe bien 28 questions d'essai sur 29. « Quel est le symbole chimique de l'or ? » passe encore.
- Les PDF scannés ne sont pas pris en charge.
- La mémoire d'une conversation disparaît à l'arrêt de l'application.
- Un seul chapitre est indexé. Le comportement sur un manuel complet n'est pas mesuré.
- MaintiDoc aide à chercher. Il ne remplace ni le manuel du constructeur, ni un technicien habilité.

## 9. Suite prévue

L'étape 2 commence par la mesure (nDCG@5 et MRR@10), puis ajoute la recherche hybride, la fusion entre texte et image, un reranker et une meilleure description des photos. Le détail est dans `PLAN_ETAPE2.md`.
