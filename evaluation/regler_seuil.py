"""Cherche le seuil de pertinence avec la recherche exacte de l'agent, reformulation comprise.

Usage : uv run python -m evaluation.regler_seuil
"""

from __future__ import annotations

import json

from maintidoc import agent, config

from .mesures import HERE, load_questions


def main() -> None:
    scope = json.loads((HERE / "questions_perimetre.json").read_text(encoding="utf-8"))
    scope += [{"question": q[lang], "precedente": "", "dans_le_perimetre": True} for q in load_questions() for lang in ("fr", "en")]
    rows = []
    for item in scope:
        context = agent._TurnContext(question=item["question"], previous_question=item["precedente"])
        context.call_count = 1
        _, results = agent._search_relevant(item["question"], None, context)
        notes = [r.get("rerank", 0.0) for r in results]
        rows.append({**item, "score": round(agent._top_score(results), 3), "rerank": round(max(notes, default=0.0), 3)})
    for signal in ("score", "rerank"):
        inside = sorted((r[signal], r["question"]) for r in rows if r["dans_le_perimetre"])
        outside = sorted(((r[signal], r["question"]) for r in rows if not r["dans_le_perimetre"]), reverse=True)
        print(signal, "| plus faibles dans le périmètre :", inside[:6])
        print(signal, "| plus forts hors sujet :", outside[:5])
        for threshold in sorted({value for value, _ in inside[:8] + outside[:5]}):
            print(f"  seuil {threshold}: rejets à tort {sum(v < threshold for v, _ in inside)}/{len(inside)}, acceptés à tort {sum(v >= threshold for v, _ in outside)}/{len(outside)}")
    name = f"seuil_{config.TEXT_EMBED_MODEL}_{config.RERANKER}.json"
    (HERE / "resultats" / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
