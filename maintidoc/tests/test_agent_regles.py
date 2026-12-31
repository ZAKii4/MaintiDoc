"""Règles de l'agent appliquées par le code, vérifiées sans LLM."""

from __future__ import annotations

from types import SimpleNamespace

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from maintidoc import agent


def _run(messages: list, *answers: AIMessage) -> tuple[AIMessage, int]:
    """Passe une suite de réponses simulées du modèle dans le middleware."""
    remaining = list(answers)

    def handler(_request: object) -> ModelResponse:
        return ModelResponse(result=[remaining.pop(0)])

    request = SimpleNamespace(messages=messages, override=lambda **kw: SimpleNamespace(**kw))
    response = agent._require_search.wrap_model_call(request, handler)
    return response.result[-1], len(answers) - len(remaining)


def _search_call() -> AIMessage:
    call = {"name": "search_document", "args": {"query": "white light"}, "id": "1"}
    return AIMessage(content="", tool_calls=[call])


def test_answer_from_memory_is_replaced_by_a_search() -> None:
    question = [HumanMessage(content="Que signifie un signal blanc clignotant ?")]
    memory = AIMessage(content="Cela peut indiquer plusieurs choses.")

    # Le rappel suffit
    message, calls = _run(question, memory, _search_call())
    assert (message.tool_calls[0]["args"]["query"], calls) == ("white light", 2)
    # Le rappel ne suffit pas : la recherche est imposée avec la question d'origine
    message, calls = _run(question, memory, memory)
    assert message.tool_calls[0]["name"] == "search_document"
    assert message.tool_calls[0]["args"]["query"] == question[0].content


def test_greetings_and_final_answers_are_left_alone() -> None:
    hello = AIMessage(content="Bonjour !")
    for text in ("Bonjour !", "Merci beaucoup", "Salut, comment vas-tu ?"):
        assert _run([HumanMessage(content=text)], hello) == (hello, 1)
    after_search = [HumanMessage(content="Q ?"), ToolMessage(content="source", tool_call_id="1")]
    final = AIMessage(content="Réponse (doc.pdf, p. 1).")
    assert _run(after_search, final) == (final, 1)


def test_absence_sentence_is_normalized_without_hiding_an_answer() -> None:
    question = "Quel couple de serrage pour le Cessna 172 ?"
    for text in (
        "Le couple de serrage du Cessna 172 n'est pas mentionné dans les documents indexés.",
        "Cette information ne figure pas dans le manuel",
    ):
        assert agent._normalize_absence(text, question) == agent.ABSENT_ANSWER
    for text in (
        "Le couple est de 42 Nm, mais la tolérance n'est pas mentionnée.",
        "Il faut couper le carburant (doc.pdf, p. 17). La durée n'est pas mentionnée.",
        "Le couple figure dans le tableau.",
    ):
        assert agent._normalize_absence(text, question) == text


def test_original_caption_is_added_only_for_the_same_image() -> None:
    figure = {"score": 0.99, "legende": "Figure 1-11. Common tie-down points.", "filename": "m.pdf", "page": 10}
    added = agent._add_original_caption("Points de fixation.", [figure])
    assert added.endswith("« Figure 1-11. Common tie-down points. » (m.pdf, p. 10)")
    assert agent._add_original_caption("Autre photo.", [{**figure, "score": 0.7}]) == "Autre photo."
    assert agent._add_original_caption("Rien.", []) == "Rien."
