"""Recherche de figures par texte : CLIP en français, CLIP après traduction, puis fusion par rang.

Usage : uv run python -m evaluation.evaluer_figures
"""

from __future__ import annotations

import json
from typing import Any

from maintidoc import agent, fusion, retrieval

from .mesures import HERE, mean, reciprocal_rank


def main() -> None:
    questions = json.loads((HERE / "questions_figures.json").read_text(encoding="utf-8"))
    hits: dict[str, list[list[bool]]] = {}

    def record(system: str, question: dict[str, Any], figures: list[dict[str, Any]]) -> None:
        hits.setdefault(system, []).append(
            [
                figure["filename"] == question["document"] and question["figure"] in str(figure.get("legende") or figure["content"])
                for figure in figures
            ]
        )

    for question in questions:
        translated = agent._translate(question["fr"])
        by_translation = retrieval.search_images(text=translated, k=10)
        described = [
            retrieval.search_text(text, ["image"], k=10) for text in (question["fr"], translated)
        ]
        record("CLIP, français direct", question, retrieval.search_images(text=question["fr"], k=10))
        record("CLIP, requête traduite", question, by_translation)
        record("CLIP, anglais écrit à la main", question, retrieval.search_images(text=question["en"], k=10))
        record("descriptions seules (fr et traduction)", question, fusion.reciprocal_rank_fusion(described, 10))
        record("fusion CLIP et descriptions", question, fusion.reciprocal_rank_fusion([by_translation, *described], 10))
    report = {
        system: {
            "questions": len(rows),
            "rang_1": sum(row[:1] == [True] for row in rows),
            "top_3": sum(any(row[:3]) for row in rows),
            "MRR@10": round(mean([reciprocal_rank(row) for row in rows]), 3),
        }
        for system, rows in hits.items()
    }
    for system, values in report.items():
        print(f"{system:40}", values)
    (HERE / "resultats").mkdir(exist_ok=True)
    (HERE / "resultats" / "figures.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
