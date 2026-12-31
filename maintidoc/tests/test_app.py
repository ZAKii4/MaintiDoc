"""Interface Streamlit : brouillon affiché, puis approuvé ou annulé avec les boutons.

Le LLM et la recherche sont simulés ; le serveur MCP, sa base et l'interface sont réels.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from maintenance import base
from maintidoc import config, workflow

DRAFT = '{"titre": "Voyant orange allumé", "description": "Le voyant orange est allumé depuis ce matin."}'
REQUEST = "Le voyant orange du GH-03 est allumé, prépare un ticket."


@pytest.fixture
def page(mcp_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    model = SimpleNamespace(bind=lambda **_: model, invoke=lambda _: SimpleNamespace(content=DRAFT))
    monkeypatch.setattr(workflow.agent, "_chat_model", lambda: model)
    monkeypatch.setattr(workflow.agent, "_get_default_agent", lambda: None)
    monkeypatch.setattr(workflow.agent, "search_bilingual", lambda query, **_: (query, []))
    monkeypatch.setattr(workflow, "_graph", None)
    with base.connect() as conn:
        conn.execute("DELETE FROM tickets")
    st.cache_resource.clear()
    app = AppTest.from_file(str(config.PROJECT_ROOT / "maintidoc" / "app.py"), default_timeout=60).run()
    assert not app.exception
    yield app
    st.cache_resource.clear()


def _click(app: AppTest, label: str) -> AppTest:
    return next(button for button in app.button if button.label == label).click().run()


def _tickets() -> list[dict]:
    return base.open_tickets("samir", "GH-03")["tickets"]


def test_ticket_is_created_only_after_the_approve_button(page: AppTest) -> None:
    page.chat_input[0].set_value(REQUEST).run()
    assert not page.exception and _tickets() == []
    assert any("Voyant orange allumé" in text.value for text in page.text), "le brouillon complet doit être visible"
    _click(page, "Approuver")
    assert not page.exception and [t["cree_par"] for t in _tickets()] == ["tarik"]
    assert any("créé pour GH-03" in block.value for block in page.markdown)
    # Le brouillon traité n'a plus de bouton : pas de second clic
    assert not [b for b in page.button if b.label in ("Approuver", "Annuler")]


def test_cancel_button_and_forbidden_user_create_nothing(page: AppTest) -> None:
    page.chat_input[0].set_value(REQUEST).run()
    _click(page, "Annuler")
    assert any("aucun ticket n'a été créé" in block.value for block in page.markdown)
    page.selectbox(key="user_id").set_value("nora").run()
    page.chat_input[0].set_value(REQUEST).run()
    assert not [b for b in page.button if b.label == "Approuver"]
    assert _tickets() == []
