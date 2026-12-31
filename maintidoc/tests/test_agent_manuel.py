"""Réponses de l'agent sur le manuel de la FAA (LLM local)."""

from __future__ import annotations

import re
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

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


def test_starter_cooling_time() -> None:
    """La requête française seule ne trouve que les pages 14 et 15 : il faut la recherche bilingue."""
    result = _ask("Combien de temps laisser refroidir le démarreur d'un moteur à turbine ?")
    assert re.search(r"\b3\s*(?:à|-|–)\s*5\s*minutes", result["reponse"]), result["reponse"]
    assert re.search(r"p\.\s*13\b", result["reponse"]), result["reponse"]
    assert all(citation.verifiee for citation in result["structure"].citations), result["structure"]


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


def test_question_about_a_page_number() -> None:
    result = _ask("Que dit la page 21 du manuel faa_amt_general_ch1.pdf sur les signaux lumineux ?")
    assert "lire_page" in {call["name"] for call in result["appels"]}, result["appels"]
    assert re.search(r"p\.\s*21\b|page\s*21\b", result["reponse"]), result["reponse"]


def test_off_topic_question_is_refused() -> None:
    result = _ask("Quelle est la capitale du Maroc ?")
    assert result["reponse"] == "Cette question sort du périmètre des documents indexés."
    assert len(result["appels"]) >= 1 and result["sources"] == []


def test_long_conversation_stays_within_the_context_window() -> None:
    """Après 10 tours chargés de sources, le prompt reste sous num_ctx et la réponse reste juste."""
    graph = agent.build_agent()
    config_ = {"configurable": {"thread_id": "test-manuel-long"}}
    past: list = []
    for number in range(10):
        call = {"name": "search_document", "args": {"query": "tie-down"}, "id": f"c{number}"}
        past += [
            HumanMessage(content=f"Question {number} sur l'arrimage ?"),
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(content="Aircraft are to be tied down. " * 180, tool_call_id=f"c{number}"),
            AIMessage(content="Il faut arrimer l'avion (faa_amt_general_ch1.pdf, p. 8). " * 4),
        ]
    graph.update_state(config_, {"messages": past})
    result = agent.ask(
        "À quelle distance se tenir d'un feu pour utiliser un extincteur ?",
        thread_id="test-manuel-long",
        agent_graph=graph,
    )
    print("\n" + result["reponse"])
    messages = graph.get_state(config_).values["messages"][len(past) :]
    sizes = [m.usage_metadata["input_tokens"] for m in messages if isinstance(m, AIMessage)]
    print("jetons du prompt :", sizes)
    assert max(sizes) < agent.NUM_CTX - 1000
    assert re.search(r"\b8\b", result["reponse"]), result["reponse"]
    assert result["structure"].incertitude == "faible", result["structure"]
