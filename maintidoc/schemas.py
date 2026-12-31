"""Sortie structurée de l'agent (SPEC.md §8.7), calculée et vérifiée par le code."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel


class Citation(BaseModel):
    document: str
    page: int
    verifiee: bool  # la page fait bien partie des sources récupérées


class ReponseStructuree(BaseModel):
    reponse: str
    citations: list[Citation]
    incertitude: Literal["faible", "moyenne", "élevée"]
    clarification_demandee: bool


def structure_answer(
    answer: str, sources: list[dict[str, Any]], *, absent: bool = False
) -> ReponseStructuree:
    """Relève les pages citées et les compare aux sources.

    Incertitude : faible si toutes les citations sont vérifiées, moyenne si une partie l'est,
    élevée si aucune ne l'est alors que des sources ont été lues, ou si l'information est absente.
    """
    known = {(str(s.get("filename") or ""), int(s.get("page") or 0)) for s in sources}
    names = sorted({name for name, _ in known if name}, key=len, reverse=True)
    named = "|".join(re.escape(name) for name in names) or r"(?!)"
    citations: list[Citation] = []
    for match in re.finditer(rf"(?:({named})\W{{0,4}})?\bp\.\s*(\d+)", answer):
        page = int(match[2])
        documents = [match[1]] if match[1] else sorted({n for n, p in known if p == page})
        document = documents[0] if len(documents) == 1 else ""
        citation = Citation(document=document, page=page, verifiee=(document, page) in known)
        if citation not in citations:
            citations.append(citation)

    verified = sum(citation.verifiee for citation in citations)
    if absent or (sources and not verified):
        uncertainty = "élevée"
    elif verified < len(citations):
        uncertainty = "moyenne"
    else:
        uncertainty = "faible"
    return ReponseStructuree(
        reponse=answer,
        citations=citations,
        incertitude=uncertainty,
        clarification_demandee=not sources and not absent and answer.rstrip().endswith("?"),
    )
