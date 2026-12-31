"""Recherche multimodale : réunit texte, tableaux et figures par rang, puis reclasse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from maintidoc import config, reranker, retrieval

RRF_CONSTANT = 60
CANDIDATES = 20


def _key(item: dict[str, Any]) -> str:
    """Une figure trouvée par sa description et par CLIP compte comme un seul élément."""
    return str(item.get("image_id") or item["id"])


def reciprocal_rank_fusion(rankings: list[list[dict[str, Any]]], k: int) -> list[dict[str, Any]]:
    """Fusionne des classements dont les scores ne sont pas comparables (mxbai, bge-m3, CLIP)."""
    points: dict[str, float] = {}
    best: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            key = _key(item)
            points[key] = points.get(key, 0.0) + 1 / (RRF_CONSTANT + rank)
            known = best.get(key)
            # À type égal, on garde le meilleur score ; la description indexée prime sur l'image CLIP
            if known is None or (known["kind"] == "image" and item["kind"] != "image") or (
                known["kind"] == item["kind"] and (item["score"] or 0) > (known["score"] or 0)
            ):
                best[key] = item
    order = sorted(points, key=points.__getitem__, reverse=True)[:k]
    return [{**best[key], "fusion": points[key]} for key in order]


def search(
    queries: list[str],
    english: str,
    kinds: list[str] | None = None,
    k: int = 5,
    *,
    user_level: str = config.DEFAULT_USER_ACCESS_LEVEL,
    reranker_folder: Path | None = None,
    use_reranker: bool = True,
) -> list[dict[str, Any]]:
    """Cherche chaque version de la question, dans chaque type de contenu, puis fusionne.

    CLIP ne comprend que l'anglais : il reçoit la version anglaise. Le filtre d'accès reste en SQL
    dans chaque recherche.
    """
    rankings = []
    for query in dict.fromkeys(queries):
        rankings.append(retrieval.search_text(query, kinds, k=CANDIDATES, user_level=user_level))
        if kinds is None:
            rankings.append(retrieval.search_text(query, ["tableau"], k=3, user_level=user_level))
            rankings.append(retrieval.search_text(query, ["image"], k=3, user_level=user_level))
    if kinds is None or "image" in kinds:
        rankings.append(retrieval.search_images(text=english, k=3, user_level=user_level))
    candidates = reciprocal_rank_fusion(rankings, CANDIDATES)
    if not use_reranker:
        return candidates[:k]
    return reranker.rerank(queries, candidates, k, reranker_folder)
