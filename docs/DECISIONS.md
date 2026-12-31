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

## D4. Chapitre 1 du manuel FAA, malgré ses 28 pages

La consigne demandait 30 à 70 pages. Le chapitre 1 (*Safety, Ground Operations & Servicing*) en a 28, mais c'est le seul centré à la fois sur la sécurité et sur les procédures, avec des photos et de vrais tableaux. Les chapitres dans la fourchette conviennent moins : 5 (physique), 6 (calcul de masse et centrage), 10 (2 tableaux), 14 (aucun tableau).

| Chapitre | Pages | Images ≥ 150 px | Tableaux détectés |
| --- | --- | --- | --- |
| 1 Safety, Ground Operations & Servicing | 28 | 19 | 3 |
| 5 Physics | 62 | 50 | 4 |
| 6 Weight & Balance | 33 | 22 | 19 |
| 10 Inspection | 39 | 15 | 2 |
| 14 Human Factors | 32 | 41 | 0 |

## D5. Document par défaut et anciens tests

`config.DEFAULT_PDF_PATH` désigne maintenant le manuel. Les anciens tests ingèrent ce chemin et attendent l'article. Leurs fichiers ne sont pas modifiés : `tests/conftest.py` leur fournit l'article.

`test_failed_reindex_keeps_previous_version` utilise une image de 64 px, que le nouveau filtre (150 px) écarterait. Ce test porte sur l'atomicité, pas sur le filtre : `conftest.py` abaisse le seuil à 64 px pour lui seul. Le filtre a son propre test, au seuil réel.

## D6. Figures vectorielles rendues en image

Dans ce manuel, beaucoup de figures sont des dessins vectoriels dont l'image intégrée n'est qu'une ombre : l'extraire donnait une silhouette noire. Le cadre complet de la figure est donc rendu à 150 dpi. Les étiquettes viennent du texte du PDF, exact, et non du VLM.

## D7. Le VLM ne transcrit plus de texte sur les photos

`qwen2.5vl:3b` inventait des inscriptions (« 1000 PSI » sur une bouteille d'azote) et inversait les chiffres du losange de risque. Il décrit seulement la scène ; toute phrase contenant un chiffre ou une citation est retirée.

## D8. Tableaux fusionnés

PyMuPDF fusionnait les figures 1-5 et 1-6 et collait les colonnes : on ne savait plus à quelle classe de feu correspondait chaque « X ». Les tableaux sont séparés à la légende, puis les cellules redécoupées sur les filets tracés.

## D9. Règles de l'agent appliquées par le code

Sur le manuel, l'agent a répondu une fois de mémoire, sans chercher. Un middleware impose désormais une recherche, sauf pour une salutation. Une phrase qui dit seulement que l'information est absente devient la phrase officielle. Si l'image fournie est une figure indexée, sa légende d'origine est ajoutée, car la traduction perd le terme exact (« points de fixation » pour *tie-down points*).

Conséquence acceptée : une question de culture générale déclenche aussi une recherche (voir D14).

## D10. Historique envoyé au LLM

Mesure : les consignes et les outils font 930 jetons, et chaque recherche en ajoute environ 1 500. Sans limite, la fenêtre de 8 192 jetons débordait vers la 6e question, et Ollama coupait alors le début du prompt. Le LLM reçoit maintenant le tour en cours entier et, pour les 4 derniers tours au plus, la question et la réponse (3 500 caractères). Une question de suivi relance donc une recherche.

## D11. Sortie structurée calculée par le code

`ask()` renvoie en plus `structure` (SPEC §8.7). Les citations sont relevées dans la réponse et comparées aux sources, ce qui est vérifiable et n'ajoute aucun appel au LLM. Faire produire ce format par le LLM est prévu à l'étape 2.

## D12. Nettoyage des tests

Une fixture supprime les documents absents avant les tests et indexés par eux, même après un échec. L'article et le manuel restent en base. Huit dossiers d'images vides, créés le 10 décembre par une session antérieure, n'ont pas été supprimés : ils ne sont pas dans la liste autorisée, sont ignorés par git et ne gênent pas.

## D13. La phrase d'absence n'écrase plus une réponse utile

- **Défaut trouvé à l'audit** : la règle de D9 ignorait les chiffres déjà présents dans la question. « Oui, la pression est de 3000 PSI, mais la tolérance n'est pas mentionnée » devenait « Cette information n'est pas présente dans le document ».
- **Correction** : la phrase entière doit être un constat d'absence (un sujet, une formule de la liste fermée, puis le document). Un chiffre protège toujours la réponse, sauf celui d'une référence reprise de la question (Cessna 172, GPT-4).
- **Limite acceptée** : au moindre doute, la phrase du modèle reste telle quelle, même si elle signale une absence.

## D14. Question hors sujet : le code répond à la place du LLM

- **Problème** : « Quelle est la capitale du Maroc ? » donnait « Rabat », tiré de la mémoire du modèle, suivi d'un avertissement.
- **Règle** : si aucune recherche ne trouve de source pertinente (score d'au moins 0,55), le code répond « Cette question sort du périmètre des documents indexés. » Le LLM n'est pas rappelé, donc rien de sa mémoire n'entre dans la réponse ni dans l'historique.
- **Pourquoi une seconde recherche en anglais** : en français, les scores se chevauchent (0,45 pour « Quel extincteur pour un feu de métal ? », 0,52 pour « Combien font 12 fois 7 ? »). Un seuil seul aurait rejeté de vraies questions de sécurité. Sous 0,55, le LLM reformule donc la question en anglais et le code cherche de nouveau.
- **Mesure** : sur 29 questions, 27 bien classées avant le réglage final de la consigne. Erreurs : une question de suivi (« Et la durée ? ») restée en français, et « le symbole chimique de l'or », proche des symboles de danger du manuel.
- **Exceptions** : une question avec image et une recherche en panne ne sont jamais déclarées hors sujet.
- **Prompt inchangé** : retirer la mention « culture générale » du prompt système a changé la réponse sur le Cessna 172 et fait échouer un test, 2 fois sur 2. La mention reste, et c'est le code qui décide.

## D15. Recherche bilingue

- **Problème** : « Combien de temps laisser refroidir le démarreur d'un moteur à turbine ? » ne trouvait que les pages 14 et 15 (0,66). La réponse est page 13.
- **Règle** : le code cherche la requête et sa traduction anglaise (`temperature=0`, cache en mémoire, rien n'est écrit sur disque). Il garde le meilleur score par passage. Une requête n'est pas traduite si elle contient un mot-outil anglais, et ni accent ni mot-outil français.
- **Nombre de passages** : les scores sont plus hauts en anglais. Avec 5 passages, un tableau trouvé seulement en français (page 21) disparaissait. La première recherche en garde donc 8, les suivantes 5.
- **Temps ajouté** : la recherche passe de 0,2 à 1,7 s environ, dont 0,7 s de traduction (médiane sur 29 questions).
- **Seuil hors sujet** : 0,55 reste bon. Sur 29 questions, 0 rejet à tort et 1 acceptation à tort (« symbole chimique de l'or », 0,595). À 0,58, une vraie question serait rejetée.

## D16. Citations contrôlées dans le texte

- **Défaut** : le code comparait les pages aux sources, mais rangeait le résultat dans `structure`, que l'interface n'affiche pas. Le texte gardait la page inventée. De plus, `app.py` reformatait la réponse après le contrôle.
- **Cause des mauvais noms de fichier** : la consigne citait en exemple « (attention is all you need.pdf, p. 5) », et le modèle recopiait ce nom. L'exemple a été retiré, et chaque passage commence par sa référence exacte.
- **Règle** : une page citée doit être celle d'un passage reçu pendant ce tour, dans le même fichier. Sinon, la citation est remplacée par « (référence non vérifiée) ». C'est la dernière étape avant l'affichage.
- **Limite** : une page citée sans nom de fichier est acceptée si un passage reçu porte ce numéro.

## D17. Dépôt officiel et historique

- `ZAKii4/MaintiDoc` devient le dépôt officiel. L'historique de développement est importé avec `git filter-repo`, et l'ancienne version reste accessible par le tag `v0-partie1-initiale`.
- Pendant l'import, les chemins personnels des anciens commits ont été remplacés par `~`. Les identifiants de commit cités dans les anciens documents ne correspondent donc plus.
- `docs/` passe à la racine. Les dépendances propres au notebook du TP (ChromaDB, Jupyter, matplotlib) sont retirées.

## D18. Outil lire_page, repris de v0

- L'outil lit tout ce qui est indexé sur une page donnée. Le filtre d'accès reste en SQL.
- Si plusieurs documents ont cette page, l'outil demande lequel, au lieu de choisir à la place de l'utilisateur.
- Le score affiché est « page demandée » : la page n'est pas comparée à une question.

# Étape 2

## D19. bge-m3 à la place de mxbai

- **Mesure** : 30 questions écrites à la main, sur les mêmes 191 passages. En français sans traduction, le MRR@10 passe de 0,510 à 0,852 ; en anglais, de 0,852 à 0,915.
- **Nuance** : dans la chaîne complète (traduction et reranker), les deux modèles sont presque à égalité. Le choix repose surtout sur les questions en français.
- **Conséquence** : chaque modèle a sa table, car leurs vecteurs ne sont pas comparables. Changer de modèle demande de réindexer. L'ancienne table reste en base et n'est plus lue.

## D20. Figures : traduction puis CLIP, sans encodeur multilingue

- **Tailles réelles** : l'encodeur `clip-ViT-B-32-multilingual-v1` fait 539 Mo, mais il est aligné sur les images du CLIP d'OpenAI (605 Mo), pas sur le nôtre. Le total dépasse la limite de 1 Go. La variante LAION multilingue fait 1,47 Go.
- **Choix** : la question est traduite, puis envoyée à CLIP et aux descriptions indexées. Sur 24 questions, le MRR@10 est de 0,523 avec CLIP en français, 0,671 avec la traduction et 0,813 avec la fusion.

## D21. Fusion par rang, seulement avec le reranker ou pour les figures

- **Constat** : la fusion seule fait tomber le MRR@10 en français de 0,864 à 0,456. Les figures et tableaux ajoutés prennent la place des bons textes.
- **Choix** : elle sert à réunir 20 candidats que le reranker relit. Sans reranker, le texte est classé par similarité.

## D22. Petit reranker au lieu de bge-reranker-v2-m3

- **Raison** : `bge-reranker-v2-m3` pèse 2,27 Go. Avec bge-m3 (1,2 Go), le total dépasse le budget de téléchargement de 3 Go et laisse moins de 6 Go de disque.
- **Choix** : `mmarco-mMiniLMv2-L12-H384-v1`, multilingue, 471 Mo, licence Apache 2.0.
- **Bibliothèque** : `transformers` directement, sans `sentence-transformers`, qui n'apporterait ici qu'une dépendance de plus.

## D23. Paires synthétiques

- **Méthode** : `qwen3:8b` écrit des questions avec une citation exacte. Le code rejette une citation absente du passage, une question vague (« la figure », « le texte ») et les doublons.
- **Fuites** : la séparation se fait par page. Les mauvais exemples de l'entraînement viennent aussi des seules pages d'entraînement.
- **Limite** : le même LLM écrit les paires d'entraînement et de test. Un gain sur ces paires peut venir du style des questions ; les 30 questions écrites à la main servent de contrôle.

## D24. Photo ambiguë : le code décide, pas le LLM

- **Règle** : une photo presque unie, floue, non reconnue, absente des documents, ou dont le nom n'est pas confirmé par une figure proche donne une question explicite, sans appel au LLM de réponse.
- **Première version abandonnée** : `qwen2.5vl:3b` jugeait lui-même la netteté. Il répondait « unclear » même sur une photo nette d'extincteur qu'il nommait bien. L'application demandait donc toujours une précision, et l'évaluation affichait un 12 sur 12 trompeur.
- **Version retenue** : la netteté est calculée (laplacien : 19 ou plus pour les figures nettes, 2 au plus pour les floues, seuil à 6). Le nom donné par le modèle doit s'accorder avec les figures que CLIP trouve de son côté.
- **Limite** : un nom faux peut encore passer. Sur 5 figures jamais utilisées pour le réglage, « control panel » a été affirmé à tort.

## D25. Le reranker initial reste le choix par défaut

- **Mesure** : sur les 153 paires synthétiques de test, le modèle adapté passe devant (MRR@10 de 0,879 contre 0,837). Sur les 30 questions écrites à la main, posées en deux langues, il recule (0,868 contre 0,899 ; nDCG@5 de 0,845 contre 0,888).
- **Chaîne complète, avec traduction** : résultat partagé. L'adapté gagne en français (0,943 contre 0,898), perd en anglais (0,917 contre 0,942), et place 58 questions sur 60 dans le top 5 au lieu de 59.
- **Choix** : `initial`. Les questions écrites à la main ressemblent plus à l'usage réel, et un gain visible surtout sur des questions écrites par le même LLM peut venir de leur style. Ces écarts portent sur 1 à 3 questions : ils ne prouvent pas une vraie différence.
- **Conséquence** : le modèle adapté reste disponible avec `MAINTIDOC_RERANKER=adapte`.

## D26. Un seuil de pertinence par modèle d'embedding

- **Mesure** avec bge-m3, sur 89 questions, recherche et reformulation comprises : la question valide la plus faible a 0,468 ; les hors sujet ont 0,494 (« symbole chimique de l'or »), puis 0,436.
- **Choix** : 0,45 pour bge-m3. Aucune question valide n'est rejetée, 1 hors sujet sur 13 passe : le même qu'avec mxbai, dont le seuil reste à 0,55.
- **Limite** : le seuil est choisi et mesuré sur les mêmes questions, et la marge est étroite (0,436 à 0,468).

- **Règle** : une photo presque unie, non reconnue, partielle, ou montrant un équipement absent des documents donne une question explicite, sans appel au LLM de réponse.
- **Limite** : la netteté est jugée par `qwen2.5vl:3b`, un petit modèle qui peut se tromper avec assurance.

## D27. L'approbation est vérifiée par le serveur, pas par le graphe

- **Raison** : un graphe ou un LLM peut être trompé. Le serveur MCP recalcule l'empreinte du ticket et la compare à celle du jeton signé.
- **Conséquence** : `create_ticket` n'est pas proposé au LLM. Le code l'appelle après la décision humaine.

## D28. Aiguillage par règles

- **Choix** : des expressions régulières reconnaissent un identifiant d'équipement et une demande de ticket. Sans identifiant, une précision est demandée.
- **Raison** : une action qui peut créer un ticket doit partir d'une demande nette, et rester testable sans LLM.

## D29. `mcp` 1.x

- **Constat** : `mcp` 2 a renommé FastMCP et casse `langchain-mcp-adapters` 0.3. La dépendance est bornée à `mcp<2`.

## D30. Les défauts trouvés par les scénarios sont corrigés par le code

- **Consignes recopiées** : une réponse qui reprend 12 mots de suite des consignes est remplacée. Une version traduite n'est pas détectée ; les consignes ne contiennent aucun secret.
- **Fausses sources** : une balise `<source>` écrite par l'utilisateur est retirée, celle d'un document est neutralisée.
- **Non corrigé** : le poème hors sujet (0,458 pour un seuil de 0,45). Régler le seuil sur ce scénario fausserait la mesure.

## D31. Pas de build Docker sans 8 Go libres

- **Constat** : environ 6 Go libres. La configuration est validée, l'image n'est pas construite. Rien n'a été supprimé pour faire de la place.
