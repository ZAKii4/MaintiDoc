"""Graphe d'approbation avec un vrai serveur MCP en HTTP local. Le LLM et la recherche sont simulés."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from maintenance import base, jetons
from maintidoc import mcp_client, workflow

DRAFT = '{"titre": "Voyant orange allumé", "description": "Le voyant orange du groupe est allumé."}'
REQUEST = "Le voyant orange du GH-03 est allumé, prépare un ticket."


@pytest.fixture(autouse=True)
def simulated(mcp_url: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Remplace le LLM et la recherche, vide les tickets et garde les prompts envoyés."""
    prompts: list[str] = []

    class Model:
        def bind(self, **_: object) -> Model:
            return self

        def invoke(self, prompt: str) -> SimpleNamespace:
            prompts.append(prompt)
            return SimpleNamespace(content=DRAFT)

    passage = {"page": 25, "score": 0.8, "content": "Check the hydraulic power unit."}
    monkeypatch.setattr(workflow.agent, "_chat_model", Model)
    monkeypatch.setattr(workflow.agent, "search_bilingual", lambda query, **_: (query, [passage]))
    monkeypatch.setattr(workflow, "_graph", None)
    with base.connect() as conn:
        conn.execute("DELETE FROM tickets")
    return prompts


def tickets() -> list[dict]:
    return base.open_tickets("samir", "GH-03")["tickets"]


def test_full_demo_light_history_draft_approval_ticket(simulated: list[str]) -> None:
    request = workflow.start(REQUEST, "tarik")
    assert request["statut"] == "en_attente" and tickets() == []
    assert request["brouillon"]["equipement_id"] == "GH-03"
    assert "2026-11-18" in simulated[0], "l'historique doit servir au brouillon"

    done = workflow.decide(request["demande_id"], "tarik", "approuver", request["empreinte"])
    assert done["statut"] == "cree"
    assert [(t["id"], t["titre"]) for t in tickets()] == [(done["ticket_id"], "Voyant orange allumé")]

    # Deuxième clic : la demande est close, et rien n'est créé en double
    with pytest.raises(workflow.ApprovalError):
        workflow.decide(request["demande_id"], "tarik", "approuver", request["empreinte"])
    # Même contenu dans une nouvelle demande : le ticket ouvert est retrouvé
    again = workflow.start(REQUEST, "tarik")
    same = workflow.decide(again["demande_id"], "tarik", "approuver", again["empreinte"])
    assert (same["statut"], same["ticket_id"]) == ("existant", done["ticket_id"])
    assert len(tickets()) == 1


def test_cancelled_draft_creates_nothing_and_cannot_be_approved() -> None:
    request = workflow.start(REQUEST, "tarik")
    assert workflow.decide(request["demande_id"], "tarik", "annuler", "")["statut"] == "annule"
    with pytest.raises(workflow.ApprovalError):
        workflow.decide(request["demande_id"], "tarik", "approuver", request["empreinte"])
    assert tickets() == []


def test_approval_is_bound_to_the_user_and_to_the_content() -> None:
    request = workflow.start(REQUEST, "tarik")
    with pytest.raises(workflow.ApprovalError, match="pour toi"):
        workflow.decide(request["demande_id"], "samir", "approuver", request["empreinte"])
    with pytest.raises(workflow.ApprovalError, match="a changé"):
        workflow.decide(request["demande_id"], "tarik", "approuver", "0" * 64)
    # Contenu modifié dans l'état après la lecture : l'approbation de l'ancien texte est refusée
    thread = {"configurable": {"thread_id": request["demande_id"]}}
    changed = {**request["brouillon"], "titre": "Autre titre"}
    workflow.get_graph().update_state(thread, {"brouillon": changed}, as_node="rediger_brouillon")
    result = workflow.decide(request["demande_id"], "tarik", "approuver", request["empreinte"])
    assert result["statut"] == "refuse" and "changé" in result["reponse"]
    assert tickets() == []


def test_unauthorized_user_is_blocked_before_any_draft(simulated: list[str]) -> None:
    result = workflow.start(REQUEST, "nora")
    assert result["statut"] == "refuse" and result["brouillon"] is None and simulated == []
    # Une lectrice peut préparer, mais le serveur refuse la création
    draft = workflow.start(REQUEST, "lina")
    refused = workflow.decide(draft["demande_id"], "lina", "approuver", draft["empreinte"])
    assert refused["statut"] == "refuse" and "rôle" in refused["reponse"]
    assert tickets() == []


def test_history_is_shown_without_draft_and_missing_id_is_asked(simulated: list[str]) -> None:
    shown = workflow.start("Quel est l'historique du gh-03 ?", "tarik")
    assert shown["statut"] == "repondu" and "2026-03-12" in shown["reponse"] and "fictives" in shown["reponse"]
    asked = workflow.start("Crée un ticket pour le voyant orange", "tarik")
    assert asked["statut"] == "precision" and "De quel équipement" in asked["reponse"]
    assert simulated == []


def test_server_refuses_missing_or_forged_identity(mcp_url: str) -> None:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    headers = {"Accept": "application/json, text/event-stream"}
    for token in (None, "faux.jeton", jetons.issue_approval("tarik", "x")):
        auth = {"Authorization": f"Bearer {token}"} if token else {}
        assert httpx.post(mcp_url, json=body, headers={**headers, **auth}).status_code == 401


def test_service_down_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAINTENANCE_MCP_URL", "http://127.0.0.1:9/mcp")
    with pytest.raises(mcp_client.MaintenanceUnavailable):
        workflow.start(REQUEST, "tarik")
