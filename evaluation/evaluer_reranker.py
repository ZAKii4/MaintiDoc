"""Compare la recherche sans reranker, avec le reranker initial et avec le reranker adapté.

Les deux rerankers reclassent exactement les mêmes candidats. « Sans reranker » est le classement par
similarité de l'application ; la fusion par rang seule est donnée à titre d'information. Deux jeux sont mesurés :
- les paires synthétiques du jeu de test, dont les pages n'ont servi ni à l'entraînement ni au choix
  du modèle ;
- les 30 questions écrites à la main, en français et en anglais.

Usage : uv run python -m evaluation.evaluer_reranker
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from maintidoc import config, fusion, reranker, retrieval

from .generer_paires import PAIRS_PATH, load_passages, normalize
from .mesures import HERE, is_expected, load_questions, mean, ndcg, reciprocal_rank


def load_pairs(split: str) -> list[dict[str, Any]]:
    pairs = [json.loads(line) for line in PAIRS_PATH.open(encoding="utf-8")]
    return [pair for pair in pairs if pair["jeu"] == split]


def contains_quote(pair: dict[str, Any], document: str, text: str) -> bool:
    """Un passage voisin qui contient aussi la citation (chevauchement) est un bon passage."""
    return document == pair["document"] and f" {normalize(pair['citation'])} " in f" {normalize(text)} "


def by_similarity(question: str, check: Callable[[dict[str, Any]], bool]) -> list[bool]:
    """Classement réel de l'application quand aucun reranker n'est installé."""
    return [check(item) for item in retrieval.search_text(question, k=fusion.CANDIDATES)]


def synthetic_cases(split: str) -> list[dict[str, Any]]:
    passages = load_passages()
    cases = []
    for pair in load_pairs(split):
        candidates = fusion.find_candidates([pair["question"]], pair["question"], user_level="technicien")
        relevant = [contains_quote(pair, c["filename"], c["content"]) for c in candidates]
        total = sum(contains_quote(pair, p["document"], p["passage"]) for p in passages)
        similar = by_similarity(pair["question"], lambda c, p=pair: contains_quote(p, c["filename"], c["content"]))
        cases.append({"question": pair["question"], "langue": pair["langue"], "candidats": candidates, "bons": relevant, "total": total, "similarite": similar})
    return cases


def manual_cases() -> list[dict[str, Any]]:
    passages = [{**p, "filename": p["document"], "content": p["passage"]} for p in load_passages()]
    cases = []
    for question in load_questions():
        total = sum(is_expected(question, p) for p in passages)
        for language in ("fr", "en"):
            candidates = fusion.find_candidates([question[language]], question["en"], user_level="technicien")
            relevant = [is_expected(question, c) for c in candidates]
            similar = by_similarity(question[language], lambda c, q=question: is_expected(q, c))
            cases.append({"question": question[language], "langue": language, "candidats": candidates, "bons": relevant, "total": total, "similarite": similar})
    return cases


def measure(cases: list[dict[str, Any]], folder: Path | None, *, similarity: bool = False) -> dict[str, Any]:
    scores: dict[str, list[tuple[float, float]]] = {"fr": [], "en": []}
    started = time.time()
    for case in cases:
        order = list(range(len(case["candidats"])))
        if folder:
            values = reranker.score(case["question"], [str(c["content"]) for c in case["candidats"]], folder)
            order.sort(key=lambda i: values[i], reverse=True)
        relevant = case["similarite"] if similarity else [case["bons"][i] for i in order]
        scores[case["langue"]].append((ndcg(relevant, case["total"]), reciprocal_rank(relevant)))
    seconds = (time.time() - started) / max(1, len(cases))
    result: dict[str, Any] = {}
    for name, values in (("tout", scores["fr"] + scores["en"]), *scores.items()):
        result[name] = {
            "n": len(values),
            "nDCG@5": round(mean([v[0] for v in values]), 3),
            "MRR@10": round(mean([v[1] for v in values]), 3),
        }
    result["s_par_question"] = round(seconds, 3)
    return result


def main() -> None:
    systems = {"fusion par rang seule": None, "initial": config.RERANKER_DIRS["initial"], "adapté": config.RERANKER_DIRS["adapte"]}
    report: dict[str, Any] = {"embedding": config.TEXT_EMBED_MODEL}
    for name, cases in (("synthétique (test)", synthetic_cases("test")), ("écrites à la main", manual_cases())):
        report[name] = {"bon passage parmi les candidats": f"{sum(any(c['bons']) for c in cases)}/{len(cases)}"}
        report[name]["sans reranker (similarité)"] = measure(cases, None, similarity=True)
        for system, folder in systems.items():
            if folder and not (folder / "config.json").is_file():
                print(f"{system} : modèle absent, non mesuré")
                continue
            report[name][system] = measure(cases, folder)
        print(name)
        for system, values in report[name].items():
            print("  ", system, ":", values)
    output = HERE / "resultats" / "reranker.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
