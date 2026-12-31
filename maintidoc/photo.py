"""Analyse d'une photo d'équipement : la relier aux documents, ou demander une précision."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageStat
from pydantic import BaseModel, ValidationError

from maintidoc import config, retrieval, vision

SAME_IMAGE_SCORE = 0.95  # similarité CLIP à partir de laquelle deux images sont la même figure
MIN_CONTRAST = 8.0  # écart type des niveaux de gris ; en dessous, l'image est presque unie
READING_PROMPT = (
    "You help a maintenance technician. Look at this picture and answer in JSON. "
    "equipment: the main piece of equipment, as a short generic English name, or an empty string "
    "if you cannot tell. clarity: 'clear' only if this equipment is easy to recognise, 'partial' if "
    "it is cut, far or blurred, 'unclear' if you cannot tell what it is. Never guess. "
    "Do not transcribe any text or number."
)


class PhotoReading(BaseModel):
    """Lecture brute du modèle de vision."""

    equipment: str
    clarity: Literal["clear", "partial", "unclear"]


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
        return PhotoReading(equipment="", clarity="unclear")
    finally:
        vision.release_vlm()  # un seul gros modèle en mémoire : qwen3:8b répond ensuite


def _is_blank(path: Path) -> bool:
    with Image.open(path) as image:
        return ImageStat.Stat(image.convert("L")).stddev[0] < MIN_CONTRAST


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
    reading = read_photo(path)
    equipment = " ".join(reading.equipment.split())[:80]
    if not equipment or reading.clarity == "unclear":
        return _clarify("Je ne reconnais pas l'équipement sur cette photo.", figures), figures
    if reading.clarity == "partial":
        reason = f"La photo est partielle ou floue. J'y vois peut-être : {equipment}."
        return _clarify(reason, figures, equipment), figures
    found = retrieval.search_text(equipment, k=1, user_level=user_level)
    if not found or found[0]["score"] < relevant_score:
        reason = f"Je vois peut-être : {equipment}, mais les documents indexés n'en parlent pas."
        return _clarify(reason, figures, equipment), figures
    return PhotoAnalysis(statut="equipement_identifie", equipement=equipment), figures
