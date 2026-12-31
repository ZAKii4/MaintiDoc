"""Règles de l'agent appliquées par le code, vérifiées sans LLM."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import pytest
from langchain.agents.middleware import ModelResponse
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from maintidoc import agent
from maintidoc.schemas import structure_answer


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


def test_answer_with_a_number_is_never_overwritten() -> None:
    """Même si le chiffre est déjà dans la question, ask() rend la réponse du LLM mot pour mot."""
    question = "La pression du Cessna 172 est-elle de 3000 PSI, page 17 ?"
    facts = (
        "Oui, la pression est de 3000 PSI, mais la tolérance",
        "Oui la pression est de 3000 PSI mais la tolérance",
        "Le Cessna 172 demande 3000 PSI et la tolérance",
        "Le Cessna 172 demande une vérification et la tolérance",
        "La pression de 3000 PSI est correcte (m.pdf, p. 17) ; la tolérance",
        "La pression est de 3000 PSI. La tolérance",
        "La tolérance de 3000 PSI",
    )
    absences = (
        "n'est pas présente dans le document",
        "n'est pas mentionnée dans le manuel",
        "ne figure pas dans les sources",
        "n'est pas indiquée dans les documents indexés",
    )
    source = {"id": "a", "kind": "texte", "filename": "m.pdf", "page": 17, "score": 0.8}
    for fact, absence in product(facts, absences):
        answer = f"{fact} {absence}."
        messages = [
            HumanMessage(content=question),
            _search_call(),
            ToolMessage(content="source", tool_call_id="1", artifact=[source]),
            AIMessage(content=answer),
        ]
        graph = SimpleNamespace(invoke=lambda *_args, state=messages: {"messages": state})
        result = agent.ask(question, thread_id="test-regles", agent_graph=graph)
        assert result["reponse"] == answer


def test_facts_worded_like_an_absence_are_kept() -> None:
    question = "La vanne HX-500 est-elle présente sur ce circuit ?"
    for text in (
        "La vanne HX-500 n'est pas présente sur ce circuit.",
        "Il faut couper le carburant si la flamme n'est pas présente.",
        "Il faut couper le carburant, mais la durée n'est pas mentionnée dans le manuel.",
    ):
        assert agent._normalize_absence(text, question) == text


def test_original_caption_is_added_only_for_the_same_image() -> None:
    figure = {"score": 0.99, "legende": "Figure 1-11. Common tie-down points.", "filename": "m.pdf", "page": 10}
    added = agent._add_original_caption("Points de fixation.", [figure])
    assert added.endswith("« Figure 1-11. Common tie-down points. » (m.pdf, p. 10)")
    assert agent._add_original_caption("Autre photo.", [{**figure, "score": 0.7}]) == "Autre photo."
    assert agent._add_original_caption("Rien.", []) == "Rien."


def _turn(number: int, answer: str = "réponse") -> list:
    return [
        HumanMessage(content=f"question {number}"),
        _search_call(),
        ToolMessage(content="x" * 5000, tool_call_id="1"),
        AIMessage(content=f"{answer} {number}"),
    ]


def test_history_keeps_recent_questions_and_answers_without_old_sources() -> None:
    current = _turn(10)[:3]
    messages = [m for number in range(10) for m in _turn(number)] + current
    kept = agent._trim_history(messages)
    # Le tour en cours est intact, avec ses sources
    assert kept[-3:] == current
    # Des tours passés, il reste les 4 derniers, sans appel d'outil ni ancien passage
    assert [m.content for m in kept[:-3]] == [
        f"{kind} {number}" for number in (6, 7, 8, 9) for kind in ("question", "réponse")
    ]


def test_history_stays_within_its_budget() -> None:
    long_answer = "y" * (agent.MAX_HISTORY_CHARS // 2)
    messages = [m for number in range(5) for m in _turn(number, long_answer)]
    kept = agent._trim_history([*messages, HumanMessage(content="suite")])
    assert sum(len(m.content) for m in kept[:-1]) <= agent.MAX_HISTORY_CHARS
    assert [m.content for m in kept if isinstance(m, HumanMessage)] == ["question 4", "suite"]


def test_structured_answer_checks_citations_against_sources() -> None:
    sources = [{"filename": "mon manuel.pdf", "page": 17}, {"filename": "autre.pdf", "page": 3}]

    good = structure_answer("Couper le carburant (mon manuel.pdf, p. 17). Voir p. 3.", sources)
    assert [(c.document, c.page, c.verifiee) for c in good.citations] == [
        ("mon manuel.pdf", 17, True),
        ("autre.pdf", 3, True),
    ]
    assert good.incertitude == "faible"
    assert structure_answer("Voir p. 17 et p. 99.", sources).incertitude == "moyenne"
    assert structure_answer("Voir (autre.pdf, p. 17).", sources).incertitude == "élevée"
    assert structure_answer("Aucune page citée.", sources).incertitude == "élevée"
    assert structure_answer(agent.ABSENT_ANSWER, [], absent=True).incertitude == "élevée"
    question = structure_answer("De quel moteur parlez-vous ?", [])
    assert question.clarification_demandee and not good.clarification_demandee


class _ScriptedLLM(GenericFakeChatModel):
    """LLM simulé : il rend ses réponses dans l'ordre et échoue si on l'appelle une fois de trop."""

    def bind_tools(self, *_args: object, **_kwargs: object) -> "_ScriptedLLM":
        return self


def _ask_scripted(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    scores: dict[str, float],
    answers: list[str],
    **kwargs: object,
) -> tuple[dict, list, list[str]]:
    """Pose une question à l'agent complet, avec un LLM et une recherche simulés."""
    script = iter([AIMessage(content=answer) for answer in answers])
    monkeypatch.setattr(agent, "_chat_model", lambda: _ScriptedLLM(messages=script))
    queries: list[str] = []

    def search(query: str, **_kwargs: object) -> list[dict]:
        queries.append(query)
        return [
            {"id": "a", "kind": "texte", "filename": "m.pdf", "page": 3, "content": "Text.", "score": scores[query]}
        ]

    monkeypatch.setattr(agent.retrieval, "search_text", search)
    graph = agent.build_agent()
    result = agent.ask(question, thread_id="simulé", agent_graph=graph, **kwargs)
    history = graph.get_state({"configurable": {"thread_id": "simulé"}}).values["messages"]
    assert next(script, None) is None, "réponses du LLM non utilisées"
    return result, history, queries


CAPITAL = "Quelle est la capitale du Maroc ?"
MEMORY = "La capitale du Maroc est Rabat."


def test_off_topic_answer_never_comes_from_the_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deux brouillons de mémoire, puis la reformulation : le LLM n'est plus appelé ensuite."""
    result, history, queries = _ask_scripted(
        monkeypatch,
        CAPITAL,
        {CAPITAL: 0.36, "capital of Morocco": 0.37},
        [MEMORY, MEMORY, "capital of Morocco"],
    )
    assert result["reponse"] == "Cette question sort du périmètre des documents indexés."
    assert queries == [CAPITAL, "capital of Morocco"]
    assert (result["sources"], result["structure"].incertitude) == ([], "élevée")
    # Rien de la mémoire du LLM ne reste dans la conversation
    assert not any("Rabat" in str(message.content) for message in history)


def test_relevant_question_is_not_declared_off_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Une question française au score faible est gardée si sa version anglaise trouve une source."""
    question = "Quel extincteur pour un feu de métal ?"
    final = "Un extincteur de classe D (m.pdf, p. 3)."
    result, _, _ = _ask_scripted(
        monkeypatch,
        question,
        {question: 0.45, "metal fire extinguisher": 0.74},
        [final, final, "metal fire extinguisher", final],
    )
    assert (result["reponse"], result["sources"][0]["score"]) == (final, 0.74)
    # Un bon score suffit : pas de reformulation
    result, _, queries = _ask_scripted(monkeypatch, question, {question: 0.7}, [final, final, final])
    assert (result["reponse"], queries) == (final, [question])


def test_question_with_an_image_is_never_off_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"name": "search_document", "args": {"query": "x"}, "id": "1"}
    script = iter([AIMessage(content="", tool_calls=[call]), AIMessage(content="Une vanne.")])
    monkeypatch.setattr(agent, "_chat_model", lambda: _ScriptedLLM(messages=script))
    monkeypatch.setattr(
        agent.retrieval,
        "search_text",
        lambda **_kwargs: [{"id": "a", "kind": "texte", "page": 1, "score": 0.3}],
    )
    result = agent.ask(
        "Que montre cette photo ?", thread_id="i", image_path="photo.png", agent_graph=agent.build_agent()
    )
    assert result["reponse"] == "Une vanne."
