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


def best_scores(rankings: list[list[dict[str, Any]]], k: int) -> list[dict[str, Any]]:
    """Réunit des recherches du même modèle : le meilleur score de chaque passage est gardé."""
    best: dict[str, dict[str, Any]] = {}
    for item in (item for ranking in rankings for item in ranking):
        if item["id"] not in best or item["score"] > best[item["id"]]["score"]:
            best[item["id"]] = item
    return sorted(best.values(), key=lambda item: item["score"], reverse=True)[:k]


def find_candidates(
    queries: list[str], english: str, kinds: list[str] | None = None, *, user_level: str
) -> list[dict[str, Any]]:
    """Candidats de tous les types, réunis par rang, avant le reranker."""
    rankings = []
    for query in dict.fromkeys(queries):
        rankings.append(retrieval.search_text(query=query, kinds=kinds, k=CANDIDATES, user_level=user_level))
        if kinds is None:
            rankings.append(retrieval.search_text(query=query, kinds=["tableau"], k=3, user_level=user_level))
            rankings.append(retrieval.search_text(query=query, kinds=["image"], k=3, user_level=user_level))
    if kinds is None or "image" in kinds:
        rankings.append(retrieval.search_images(text=english, k=3, user_level=user_level))
    return reciprocal_rank_fusion(rankings, CANDIDATES)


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

    Sans reranker, le texte est classé par similarité : la fusion par rang seule y donne trop de
    place aux figures (MRR@10 de 0,46 au lieu de 0,86 sur nos questions en français).
    """
    figures_only = kinds is not None and set(kinds) <= {"image", "description_image"}
    folder = (reranker_folder or reranker.active_folder()) if use_reranker else None
    if folder is None and not figures_only:
        found = [
            retrieval.search_text(query=query, kinds=kinds, k=k, user_level=user_level)
            for query in dict.fromkeys(queries)
        ]
        return best_scores(found, k)
    candidates = find_candidates(queries, english, kinds, user_level=user_level)
    # Pour les figures, les notes du reranker (réglé sur du texte) ne remplacent pas les images CLIP
    if folder is None or figures_only:
        return candidates[:k]
    return reranker.rerank(queries, candidates, k, folder)
