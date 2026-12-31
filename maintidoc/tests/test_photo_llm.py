"""Analyse de photo avec les vrais modèles. Photos : figures du manuel, telles quelles ou abîmées."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from PIL import Image, ImageFilter

from maintidoc import agent, config, db


@pytest.fixture
def extinguisher(manual_document_id: str) -> Path:
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT chemin FROM images_clip WHERE document_id = %s AND legende LIKE 'Figure 1-4.%%';",
            (manual_document_id,),
        ).fetchone()
    return config.PROJECT_ROOT / row[0]


def _ask(path: Path, question: str) -> dict:
    return agent.ask(question, thread_id=f"test-photo-{uuid.uuid4().hex}", image_path=path)


def test_known_photo_gets_a_sourced_answer(extinguisher: Path) -> None:
    result = _ask(extinguisher, "Quel est cet équipement ?")
    structure = result["structure"]
    assert not structure.clarification_demandee, structure.reponse
    assert any(c.page == 6 and c.verifiee for c in structure.citations), structure.reponse


def test_unreadable_photo_gets_a_question(
    extinguisher: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path)
    blurred = tmp_path / "floue.png"
    with Image.open(extinguisher) as image:
        image.convert("RGB").resize((12, 12)).resize((400, 400)).filter(ImageFilter.GaussianBlur(25)).save(blurred)
    result = _ask(blurred, "Quel est cet équipement ?")
    assert result["structure"].clarification_demandee, result["reponse"]
    assert "De quel équipement s'agit-il" in result["reponse"] and result["appels"] == []
