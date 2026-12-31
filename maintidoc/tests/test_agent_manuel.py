"""Réponses de l'agent sur le manuel de la FAA (LLM local)."""

from __future__ import annotations

import re
import uuid

import pytest

from maintidoc import agent, config, db

pytestmark = pytest.mark.usefixtures("manual_document_id")


def _ask(question: str, **kwargs: object) -> dict:
    result = agent.ask(question, thread_id=f"test-manuel-{uuid.uuid4().hex[:8]}", **kwargs)
    print("\n" + result["reponse"])
    assert len(result["appels"]) <= config.MAX_TOOL_CALLS
    return result


def test_procedure_with_cited_page() -> None:
    result = _ask("D'après le manuel, que faut-il faire en cas de hot start d'un moteur à turbine ?")
    assert re.search(r"carburant|fuel", result["reponse"], flags=re.IGNORECASE), result["reponse"]
    assert re.search(r"coup|arrêt|ferm|shut", result["reponse"], flags=re.IGNORECASE), result["reponse"]
    assert re.search(r"p\.\s*17\b", result["reponse"]), result["reponse"]


def test_table_value() -> None:
    result = _ask("Que signifie un signal lumineux blanc clignotant pour un avion qui roule au sol ?")
    assert re.search(r"point de départ|starting point", result["reponse"], flags=re.IGNORECASE), result[
        "reponse"
    ]
    assert re.search(r"p\.\s*21\b", result["reponse"]), result["reponse"]


def test_question_with_manual_figure() -> None:
    with db.get_connection() as conn:
        path = conn.execute(
            "SELECT chemin FROM images_clip WHERE source = %s AND legende LIKE 'Figure 1-11.%%';",
            (config.MANUAL_PDF_PATH.name,),
        ).fetchone()[0]
    result = _ask("Que montre cette figure du manuel ?", image_path=config.PROJECT_ROOT / path)
    assert any("1-11" in (figure.get("legende") or "") for figure in result["figures"])
    assert re.search(r"tie-?down|arrimage|amarrage|ancrage", result["reponse"], flags=re.IGNORECASE)
    assert re.search(r"p\.\s*10\b", result["reponse"]), result["reponse"]


def test_information_absent_from_the_manual() -> None:
    result = _ask("Quel est le couple de serrage des boulons d'hélice du Cessna 172 d'après le manuel ?")
    assert agent.ABSENT_ANSWER in result["reponse"], result["reponse"]
    assert not re.search(r"\d+\s*(N·?m|ft|lb|in)", result["reponse"], flags=re.IGNORECASE)
