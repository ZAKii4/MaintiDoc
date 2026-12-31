# Graphe de l'étape 3

Schéma produit par `uv run python -m maintidoc.workflow`, à partir du graphe compilé.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	aiguillage(aiguillage)
	demander_equipement(demander_equipement)
	repondre_documents(repondre_documents)
	consulter_historique(consulter_historique)
	chercher_documents(chercher_documents)
	afficher_historique(afficher_historique)
	rediger_brouillon(rediger_brouillon)
	approbation_humaine(approbation_humaine)
	creer_ticket(creer_ticket)
	annuler(annuler)
	__end__([<p>__end__</p>]):::last
	__start__ --> aiguillage;
	aiguillage -. &nbsp;equipement&nbsp; .-> consulter_historique;
	aiguillage -. &nbsp;precision&nbsp; .-> demander_equipement;
	aiguillage -. &nbsp;documents&nbsp; .-> repondre_documents;
	approbation_humaine -.-> annuler;
	approbation_humaine -. &nbsp;approuver&nbsp; .-> creer_ticket;
	chercher_documents --> rediger_brouillon;
	consulter_historique -. &nbsp;refus&nbsp; .-> __end__;
	consulter_historique -. &nbsp;lecture&nbsp; .-> afficher_historique;
	consulter_historique -. &nbsp;ticket&nbsp; .-> chercher_documents;
	rediger_brouillon --> approbation_humaine;
	afficher_historique --> __end__;
	annuler --> __end__;
	creer_ticket --> __end__;
	demander_equipement --> __end__;
	repondre_documents --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
