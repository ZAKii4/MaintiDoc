"""Compare des modèles d'embedding sur les mêmes fragments, en français et en anglais.

Usage : uv run python -m evaluation.comparer_embeddings mxbai-embed-large bge-m3
"""

from __future__ import annotations

import json
import sys

from maintidoc import agent, config, db, embeddings, retrieval

from .mesures import HERE, is_expected, load_questions, mean, reciprocal_rank


def use_model(model: str) -> None:
    config.TEXT_EMBED_MODEL = model
    config.PGVECTOR_TABLE = config.chunk_table(model)
    config.PGVECTOR_DATA_TABLE = f"data_{config.PGVECTOR_TABLE}"
    embeddings._text_embed_model = None


def copy_chunks(source: str, model: str) -> int:
    """Remplit la table du modèle avec les fragments de la table source, réencodés."""
    use_model(model)
    db.init_schema()
    with db.get_connection() as conn:
        rows = conn.execute(f"SELECT text, metadata_, node_id FROM {source} ORDER BY id;").fetchall()
    vectors = embeddings.embed_texts([row[0] for row in rows])
    with db.get_connection() as conn, conn.transaction():
        conn.execute(f"DELETE FROM {config.PGVECTOR_DATA_TABLE};")
        for (text, metadata, node_id), vector in zip(rows, vectors):
            conn.execute(
                f"INSERT INTO {config.PGVECTOR_DATA_TABLE} (text, metadata_, node_id, embedding) "
                "VALUES (%s, %s, %s, %s::vector);",
                (text, json.dumps(metadata), node_id, str(vector)),
            )
    return len(rows)


def evaluate(model: str) -> dict:
    use_model(model)
    report: dict = {}
    for mode in ("fr", "en", "fr+en"):
        ranks: dict[str, int | None] = {}
        for question in load_questions():
            lists = [retrieval.search_text(question[lang], k=10) for lang in mode.split("+")]
            hits = [is_expected(question, item) for item in agent._merge(*lists, k=10)]
            ranks[question["id"]] = hits.index(True) + 1 if any(hits) else None
        report[mode] = {}
        for name, prefix in (("article", "Q"), ("manuel", "M"), ("tout", "")):
            selected = [rank for key, rank in ranks.items() if key.startswith(prefix)]
            report[mode][name] = {
                "questions": len(selected),
                "rang_1": sum(rank == 1 for rank in selected),
                "top_5": sum(rank is not None and rank <= 5 for rank in selected),
                "MRR@10": round(mean([reciprocal_rank([False] * (r - 1) + [True]) if r else 0.0 for r in selected]), 3),
            }
        report[mode]["rangs"] = ranks
    return report


def main(models: list[str]) -> None:
    source = config.PGVECTOR_DATA_TABLE  # table du modèle configuré, remplie par l'indexation
    results = {}
    for model in models:
        if f"data_{config.chunk_table(model)}" != source:
            print(f"{model} : {copy_chunks(source, model)} fragments encodés")
        results[model] = evaluate(model)
        for mode, values in results[model].items():
            print(f"{model:20} {mode:6}", {k: v for k, v in values.items() if k != "rangs"})
            print(" " * 28, "hors du top 5 :", {k: r for k, r in values["rangs"].items() if not r or r > 5})
    output = HERE / "resultats" / "embeddings.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or ["mxbai-embed-large", "bge-m3"])
