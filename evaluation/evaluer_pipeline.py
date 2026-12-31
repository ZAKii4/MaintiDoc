"""Compare des chaînes de recherche complètes, et cherche le seuil de pertinence de chacune.

Chaque question française est aussi cherchée dans sa traduction, comme dans l'agent. Les traductions
du LLM sont gardées dans donnees/traductions.json, pour que toutes les variantes aient les mêmes.

Usage : uv run python -m evaluation.evaluer_pipeline [mxbai-embed-large bge-m3]
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any

from maintidoc import agent, config, fusion, retrieval

from .comparer_embeddings import use_model
from .mesures import HERE, is_expected, load_questions, mean, reciprocal_rank

CACHE = HERE / "donnees" / "traductions.json"


def translations(questions: list[str]) -> dict[str, str]:
    known = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.is_file() else {}
    for question in questions:
        if question not in known:
            known[question] = question if agent._is_english(question) else agent._translate(question)
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(known, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return known


def merged(query: str, english: str, k: int) -> list[dict[str, Any]]:
    """Étape 1 : une liste par langue, triée par score."""
    return agent._merge(*(retrieval.search_text(q, k=k) for q in dict.fromkeys((query, english))), k=k)


def variants() -> dict[str, Callable[[str, str, int], list[dict[str, Any]]]]:
    chains: dict[str, Callable[[str, str, int], list[dict[str, Any]]]] = {
        "bilingue": merged,
        "fusion": lambda q, e, k: fusion.find_candidates([q, e], e, user_level="technicien")[:k],
    }
    for name, folder in config.RERANKER_DIRS.items():
        if (folder / "config.json").is_file():
            chains[f"fusion + reranker {name}"] = lambda q, e, k, f=folder: fusion.search([q, e], e, k=k, reranker_folder=f)
    return chains


def best_threshold(inside: list[float], outside: list[float]) -> dict[str, Any]:
    """Seuil qui fait le moins d'erreurs ; à égalité, celui qui rejette le moins de vraies questions."""
    options = sorted({round(value, 3) for value in inside + outside})
    errors = {t: (sum(v < t for v in inside), sum(v >= t for v in outside)) for t in options}
    threshold = min(errors, key=lambda t: (sum(errors[t]), errors[t][0], t))
    return {"seuil": threshold, "rejets_a_tort": errors[threshold][0], "acceptes_a_tort": errors[threshold][1]}


def main(models: list[str]) -> None:
    questions = load_questions()
    scope = json.loads((HERE / "questions_perimetre.json").read_text(encoding="utf-8"))
    scope = [item for item in scope if not item["precedente"]]  # sans la reformulation du LLM
    english = translations([q["fr"] for q in questions] + [q["en"] for q in questions] + [s["question"] for s in scope])
    report: dict[str, Any] = {}
    for model in models:
        use_model(model)
        for name, search in variants().items():
            ranks: dict[str, list[int | None]] = {"fr": [], "en": []}
            missing = []
            for question in questions:
                for language in ranks:
                    text = question[language]
                    hits = [is_expected(question, item) for item in search(text, english[text] if language == "fr" else text, 10)]
                    rank = hits.index(True) + 1 if any(hits) else None
                    ranks[language].append(rank)
                    if not rank or rank > 5:
                        missing.append(f"{question['id']}-{language}:{rank}")
            row: dict[str, Any] = {
                language: {
                    "rang_1": sum(r == 1 for r in values),
                    "top_5": sum(r is not None and r <= 5 for r in values),
                    "MRR@10": round(mean([reciprocal_rank([False] * (r - 1) + [True]) if r else 0.0 for r in values]), 3),
                }
                for language, values in ranks.items()
            }
            row["hors_top_5"] = missing
            signals = {"score": lambda items: agent._top_score(items)}
            if "reranker" in name:
                signals["rerank"] = lambda items: max(i["rerank"] for i in items)
            for signal, value in signals.items():
                values = [(s["dans_le_perimetre"], value(search(s["question"], english[s["question"]], 8))) for s in scope]
                inside, outside = [v for ok, v in values if ok], [v for ok, v in values if not ok]
                row[f"seuil sur {signal}"] = {**best_threshold(inside, outside), "min_dedans": round(min(inside), 3), "max_dehors": round(max(outside), 3)}
            report[f"{model} | {name}"] = row
            print(f"{model} | {name}")
            for key, value in row.items():
                print("    ", key, value)
    output = HERE / "resultats" / "chaines.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or ["mxbai-embed-large", "bge-m3"])
