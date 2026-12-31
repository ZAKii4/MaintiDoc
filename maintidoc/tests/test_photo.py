"""Analyse de photo : réponse ou demande de précision. Le modèle de vision est simulé."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFilter

from maintidoc import agent, config, photo
from maintidoc.schemas import structure_answer

FIGURE = {
    "id": "f", "kind": "image", "filename": "m.pdf", "page": 10, "score": 0.6,
    "legende": "Figure 1-11. Common tie-down points.", "chemin": "x.png", "content": "",
}  # fmt: skip


@pytest.fixture
def picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path)
    image = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(image).rectangle((60, 40, 220, 160), fill="black")
    path = tmp_path / "photo.png"
    image.save(path)
    return path


def _simulate(
    monkeypatch: pytest.MonkeyPatch, reading: str, clip: float = 0.6, text: float = 0.8, legend: str = FIGURE["legende"]
) -> None:
    monkeypatch.setattr(photo.vision, "ask_vlm_json", lambda *_args: reading)
    monkeypatch.setattr(photo.retrieval, "search_images", lambda **_kw: [{**FIGURE, "score": clip, "legende": legend}])
    monkeypatch.setattr(photo.retrieval, "search_text", lambda *_args, **_kw: [{"score": text, "filename": "m.pdf", "page": 3, "content": ""}])


@pytest.mark.parametrize(
    ("reading", "text", "expected"),
    [
        ('{"equipment": ""}', 0.8, "Je ne reconnais pas"),
        # Nom faux mais présent dans le manuel : la figure proche (points d'arrimage) le contredit
        ('{"equipment": "fire extinguisher"}', 0.8, "ne le confirment pas"),
        ('{"equipment": "aircraft"}', 0.8, "ne le confirment pas"),
        ('{"equipment": "coffee machine"}', 0.3, "n'en parlent pas"),
        ("réponse illisible", 0.8, "Je ne reconnais pas"),
    ],
)
def test_ambiguous_photo_gets_an_explicit_question_without_the_llm(
    monkeypatch: pytest.MonkeyPatch, picture: Path, reading: str, text: float, expected: str
) -> None:
    _simulate(monkeypatch, reading, text=text)
    # agent_graph=object() : tout appel au LLM ferait échouer le test
    result = agent.ask("C'est quoi ?", thread_id="p", image_path=picture, agent_graph=object())
    structure = result["structure"]
    assert expected in result["reponse"] and "De quel équipement s'agit-il" in result["reponse"]
    assert structure.clarification_demandee and structure.incertitude == "élevée"
    # La figure proposée est réelle : sa page est vérifiée
    assert [(c.page, c.verifiee) for c in structure.citations] == [(10, True)]


def test_clear_photo_and_known_figure_are_answered(monkeypatch: pytest.MonkeyPatch, picture: Path) -> None:
    _simulate(monkeypatch, '{"equipment": "fire extinguishers"}', legend="Figure 1-4. Carbon dioxide fire extinguisher.")
    analysis, _ = photo.analyze(picture, relevant_score=0.55)
    assert (analysis.statut, analysis.equipement) == ("equipement_identifie", "fire extinguishers")
    # Même image qu'une figure indexée : le modèle de vision n'est pas consulté
    _simulate(monkeypatch, "jamais lu", clip=0.99)
    assert photo.analyze(picture, relevant_score=0.55)[0].statut == "figure_connue"


def test_blurred_photo_is_refused_without_the_vision_model(
    monkeypatch: pytest.MonkeyPatch, picture: Path
) -> None:
    _simulate(monkeypatch, "jamais lu")
    monkeypatch.setattr(photo.vision, "ask_vlm_json", lambda *_args: pytest.fail("VLM appelé"))
    with Image.open(picture) as image:
        image.filter(ImageFilter.GaussianBlur(12)).save(picture)
    analysis, _ = photo.analyze(picture, relevant_score=0.55)
    assert analysis.statut == "ambigue" and "trop floue" in analysis.clarification


def test_blank_photo_is_refused_before_any_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "noir.png"
    Image.new("RGB", (200, 200), (12, 12, 12)).save(path)
    monkeypatch.setattr(photo.retrieval, "search_images", lambda **_kw: pytest.fail("CLIP appelé"))
    analysis, _ = photo.analyze(path, relevant_score=0.55)
    assert analysis.statut == "ambigue" and "presque unie" in analysis.clarification


def test_greeting_is_not_a_clarification() -> None:
    hello = "Bonjour ! Comment puis-je vous aider ?"
    assert not structure_answer(hello, [], greeting=True).clarification_demandee
    assert structure_answer("De quel moteur parlez-vous ?", []).clarification_demandee
    assert agent._is_greeting("Bonjour !") and not agent._is_greeting("Bonjour, quel extincteur ?")
