# Journal des tâches

## Tâche 1 : T4, sécurisation et T5

- **Fait** : filtre `kinds` et `num_ctx` corrigés, chemins d'image restreints, ingestion atomique, interface Streamlit.
- **Preuve** : commits `bd06a43`, `fbc0792` et « MaintiDoc T5 » ; suite complète 16 passed ; benchmark 16/17 ; 3 passages « injection or table_bleu » verts.
- **Problèmes** : la question Q05 du benchmark (« dimension of the model dmodel ») sort du top 5 ; l'agent donnait un score BLEU quand on demandait ROUGE, corrigé (voir D2).
