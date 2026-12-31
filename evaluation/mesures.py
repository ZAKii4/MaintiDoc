"""Mesures de recherche partagées par les scripts d'évaluation."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def load_questions() -> list[dict[str, Any]]:
    """Les 30 questions écrites à la main, chacune en français et en anglais."""
    return json.loads((HERE / "questions_bilingues.json").read_text(encoding="utf-8"))


def is_expected(question: dict[str, Any], item: dict[str, Any]) -> bool:
    """Le passage vient du bon document et contient le texte attendu (à la page attendue)."""
    if item["filename"] != question["document"]:
        return False
    content = " ".join(str(item["content"]).split())
    if "texte" in question:
        return item["page"] == question["page"] and question["texte"] in content
    return re.search(question["motif"], content, flags=re.IGNORECASE) is not None


def reciprocal_rank(relevant: Sequence[bool], k: int = 10) -> float:
    return next((1 / rank for rank, hit in enumerate(relevant[:k], start=1) if hit), 0.0)


def ndcg(relevant: Sequence[bool], total: int, k: int = 5) -> float:
    """nDCG binaire ; total est le nombre de bons passages qui existent."""
    gain = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(relevant[:k], start=1) if hit)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(total, k) + 1))
    return gain / ideal if ideal else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
