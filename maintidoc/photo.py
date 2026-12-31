"""Analyse d'une photo d'équipement : la relier aux documents, ou demander une précision."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageStat
from pydantic import BaseModel, ValidationError

from maintidoc import config, retrieval, vision

SAME_IMAGE_SCORE = 0.95  # similarité CLIP à partir de laquelle deux images sont la même figure
MIN_CONTRAST = 8.0  # écart type des niveaux de gris ; en dessous, l'image est presque unie
# Écart type du laplacien sur 256 pixels. Mesuré : 19 ou plus sur les figures nettes, 2 au plus sur
# les mêmes images floutées. Le modèle de vision, lui, se dit incertain même sur une photo nette.
MIN_SHARPNESS = 6.0
SHARPNESS_SIZE = 256
# Mots présents partout dans le manuel : ils ne confirment pas un équipement précis
GENERIC_WORDS = {"aircraft", "airplane", "plane", "equipment", "machine", "tool", "unit", "device", "the", "and"}
READING_PROMPT = (
    "Name the main piece of equipment in this picture for a maintenance technician. Answer in JSON. "
    "equipment: a short generic English name of 1 to 4 words, or an empty string if no equipment "
    "can be recognised. Do not transcribe any text or number."
)


class PhotoReading(BaseModel):
    """Lecture brute du modèle de vision."""

    equipment: str


class PhotoAnalysis(BaseModel):
    """Décision prise par le code à partir de la photo."""

    statut: Literal["figure_connue", "equipement_identifie", "ambigue"]
    equipement: str = ""
    raison: str = ""
    clarification: str = ""


def read_photo(path: Path) -> PhotoReading:
    """Fait nommer l'équipement par le VLM. Une réponse mal formée compte comme illisible."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    version = hashlib.sha256(READING_PROMPT.encode()).hexdigest()[:8]
    try:
        raw = vision.ask_vlm_json(
            path, READING_PROMPT, f"{digest}:photo:{version}", PhotoReading.model_json_schema()
        )
        return PhotoReading.model_validate_json(raw)
    except ValidationError:
        return PhotoReading(equipment="")
    finally:
        vision.release_vlm()  # un seul gros modèle en mémoire : qwen3:8b répond ensuite


def _is_blank(path: Path) -> bool:
    with Image.open(path) as image:
        return ImageStat.Stat(image.convert("L")).stddev[0] < MIN_CONTRAST


def _sharpness(path: Path) -> float:
    with Image.open(path) as image:
        gray = image.convert("L")
    gray.thumbnail((SHARPNESS_SIZE, SHARPNESS_SIZE))
    a = np.asarray(gray, dtype=float)
    if min(a.shape) < 3:
        return 0.0
    edges = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(edges.std())


def _words(text: str) -> set[str]:
    """Mots utiles, au singulier approché : « extinguishers » et « extinguisher » se valent."""
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower())} - GENERIC_WORDS


def _confirmed(equipment: str, figures: list[dict[str, Any]], passages: list[dict[str, Any]]) -> bool:
    """Le nom donné par le VLM doit s'accorder avec les figures que CLIP trouve de son côté.

    Accord : un mot commun avec une légende, ou un passage sur ce nom à la même page qu'une figure.
    """
    names = _words(equipment)
    if not names:
        return False
    if any(names & _words(_caption(figure)) for figure in figures):
        return True
    pages = {(figure["filename"], figure["page"]) for figure in figures}
    return any(
        (p["filename"], p["page"]) in pages and names <= _words(str(p.get("content") or "")) for p in passages
    )


def _caption(figure: dict[str, Any]) -> str:
    text = str(figure.get("legende") or "").split(" [This image")[0].strip()
    return f"« {text} » ({figure['filename']}, p. {figure['page']})" if text else ""


def _clarify(reason: str, figures: list[dict[str, Any]], equipment: str = "") -> PhotoAnalysis:
    """Question explicite. Les figures proches sont proposées sans affirmer que c'en est une."""
    captions = list(dict.fromkeys(caption for f in figures if (caption := _caption(f))))[:3]
    question = f"{reason} De quel équipement s'agit-il, et que veux-tu savoir ?"
    if captions:
        question += "\n\nFigures les plus proches, à titre d'indication :\n" + "\n".join(
            f"- {caption}" for caption in captions
        )
    return PhotoAnalysis(
        statut="ambigue", equipement=equipment, raison=reason, clarification=question
    )


def analyze(
    image_path: str | Path,
    *,
    user_level: str = config.DEFAULT_USER_ACCESS_LEVEL,
    relevant_score: float,
) -> tuple[PhotoAnalysis, list[dict[str, Any]]]:
    """Décide si la photo permet de répondre. Renvoie aussi les figures les plus proches."""
    path = Path(image_path)
    if _is_blank(path):
        return _clarify("La photo est presque unie : je n'y distingue aucun équipement.", []), []
    figures = retrieval.search_images(image=path, k=3, user_level=user_level)
    if figures and figures[0]["score"] >= SAME_IMAGE_SCORE:
        return PhotoAnalysis(statut="figure_connue"), figures
    if _sharpness(path) < MIN_SHARPNESS:
        return _clarify("La photo est trop floue pour reconnaître l'équipement.", figures), figures
    equipment = " ".join(read_photo(path).equipment.split())[:80]
    if not equipment:
        return _clarify("Je ne reconnais pas l'équipement sur cette photo.", figures), figures
    found = retrieval.search_text(equipment, k=3, user_level=user_level)
    if not found or found[0]["score"] < relevant_score:
        reason = f"Je vois peut-être : {equipment}, mais les documents indexés n'en parlent pas."
        return _clarify(reason, figures, equipment), figures
    if not _confirmed(equipment, figures, found):
        reason = f"Je vois peut-être : {equipment}, mais les figures du manuel ne le confirment pas."
        return _clarify(reason, figures, equipment), figures
    return PhotoAnalysis(statut="equipement_identifie", equipement=equipment), figures
