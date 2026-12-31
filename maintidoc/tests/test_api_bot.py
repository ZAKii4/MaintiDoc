"""API et bot, avec un vrai serveur MCP. L'API Telegram, le LLM et la recherche sont simulés."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from telegram import Update
from telegram.ext import ApplicationBuilder
from telegram.request import BaseRequest

from maintenance import base
from maintidoc import api, bot, config, workflow
from maintidoc.schemas import structure_answer

KEYS = {"tarik": "cle-de-test-tarik-0123456789", "nora": "cle-de-test-nora-01234567890", "lina": "cle-de-test-lina-01234567890"}
BOT_KEY = "cle-de-test-du-bot-0123456789"
SOURCE = {"filename": "m.pdf", "page": 13, "kind": "texte", "score": 0.8, "content": "secret interne", "chemin": "/x"}


@pytest.fixture(autouse=True)
def service(mcp_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Vide les tickets et note chaque appel à l'agent documentaire."""
    monkeypatch.setenv("API_USER_KEYS", ",".join(f"{name}:{key}" for name, key in KEYS.items()))
    monkeypatch.setenv("BOT_SERVICE_KEY", BOT_KEY)
    monkeypatch.setenv("TELEGRAM_USERS", "111:tarik,222:nora")
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path)
    monkeypatch.setattr(workflow, "_graph", None)
    calls: list[dict[str, Any]] = []

    def fake_ask(question: str, **options: Any) -> dict[str, Any]:
        calls.append({"question": question, **options})
        text = "Entre 3 et 5 minutes. (m.pdf, p. 13)"
        return {"reponse": text, "sources": [SOURCE], "duree": 0.1, "structure": structure_answer(text, [SOURCE])}

    class Model:
        def bind(self, **_: object) -> Model:
            return self

        def invoke(self, _: str) -> SimpleNamespace:
            return SimpleNamespace(content='{"titre": "Voyant orange", "description": "Le voyant est allumé."}')

    monkeypatch.setattr(workflow.agent, "ask", fake_ask)
    monkeypatch.setattr(workflow.agent, "_chat_model", Model)
    monkeypatch.setattr(workflow.agent, "search_bilingual", lambda query, **_: (query, []))
    with base.connect() as conn:
        conn.execute("DELETE FROM tickets")
    return calls


def client(name: str) -> TestClient:
    return TestClient(api.app, headers={"Authorization": f"Bearer {KEYS[name]}"}, raise_server_exceptions=False)


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "red").save(buffer, "PNG")
    return buffer.getvalue()


def ticket_count() -> int:
    return len(base.open_tickets("samir", "GH-03")["tickets"])


# --- API ---


@pytest.mark.parametrize("path", ["/ask", "/analyze", "/tickets", "/approve", "/cancel"])
def test_every_action_needs_a_key(path: str) -> None:
    for headers in ({}, {"Authorization": "Bearer faux"}, {"Authorization": "Bearer "}):
        assert TestClient(api.app).post(path, headers=headers, json={}).status_code == 401


def test_empty_or_short_server_keys_never_open_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOT_SERVICE_KEY", "")
    monkeypatch.setenv("API_USER_KEYS", "tarik:court,nora:")
    for key in ("", "court"):
        headers = {"Authorization": f"Bearer {key}", "X-Telegram-User": "111"}
        assert TestClient(api.app).get("/history/GH-03", headers=headers).status_code == 401


def test_only_the_bot_key_may_name_a_telegram_user() -> None:
    http = TestClient(api.app)
    trusted = {"Authorization": f"Bearer {BOT_KEY}"}
    assert http.get("/history/GH-03", headers={**trusted, "X-Telegram-User": "111"}).status_code == 200
    assert http.get("/history/GH-03", headers={**trusted, "X-Telegram-User": "999"}).status_code == 403
    assert http.get("/history/GH-03", headers=trusted).status_code == 403
    # Une clé personnelle garde sa propre identité, même avec l'en-tête d'un autre
    spoofed = {"Authorization": f"Bearer {KEYS['nora']}", "X-Telegram-User": "111"}
    assert http.get("/history/GH-03", headers=spoofed).status_code == 403


def test_ask_uses_the_role_of_the_user_and_hides_internal_data(service: list[dict]) -> None:
    answer = client("lina").post("/ask", json={"question": "Et le démarreur ?"}).json()
    assert answer["citations"][0]["page"] == 13 and answer["incertitude"] == "faible"
    assert "secret interne" not in json.dumps(answer) and "chemin" not in json.dumps(answer)
    client("tarik").post("/ask", json={"question": "Et le démarreur ?"})
    assert [(c["user_level"], c["thread_id"]) for c in service] == [("public", "lina/principale"), ("technicien", "tarik/principale")]


def test_analyze_checks_the_image(service: list[dict]) -> None:
    http = client("tarik")
    assert http.post("/analyze", files={"image": ("x.png", b"pas une image")}).status_code == 422
    assert service == []
    assert http.post("/analyze", files={"image": ("../../x.png", png())}).status_code == 200
    assert Path(service[0]["image_path"]).parent == config.UPLOADS_DIR


def test_ticket_needs_the_approval_of_its_author() -> None:
    body = {"equipment_id": "GH-03", "probleme": "le voyant orange reste allumé"}
    draft = client("tarik").post("/tickets", json=body).json()
    decision = {"demande_id": draft["demande_id"], "empreinte": draft["empreinte"]}
    assert draft["statut"] == "en_attente" and ticket_count() == 0
    assert client("nora").post("/approve", json=decision).status_code == 409
    assert client("tarik").post("/approve", json={**decision, "empreinte": "0" * 64}).status_code == 409
    assert ticket_count() == 0
    assert client("tarik").post("/approve", json=decision).json()["statut"] == "cree"
    assert client("tarik").post("/approve", json=decision).status_code == 409
    assert ticket_count() == 1
    # Droits : une lectrice ne crée rien, et un autre atelier ne voit rien
    assert client("lina").post("/tickets", json=body).status_code == 403
    assert client("nora").post("/tickets", json=body).status_code == 403
    assert client("nora").get("/tickets/GH-03").status_code == 403


def test_cancelled_draft_cannot_be_approved() -> None:
    draft = client("tarik").post("/tickets", json={"equipment_id": "GH-03", "probleme": "voyant orange"}).json()
    decision = {"demande_id": draft["demande_id"], "empreinte": draft["empreinte"]}
    assert client("tarik").post("/cancel", json=decision).json()["statut"] == "annule"
    assert client("tarik").post("/approve", json=decision).status_code == 409 and ticket_count() == 0


def test_failures_do_not_leak_details(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise ValueError("mot de passe : 1234")

    monkeypatch.setattr(workflow, "start", broken)
    response = client("tarik").post("/ask", json={"question": "x"})
    assert (response.status_code, response.json()) == (500, {"detail": "Erreur interne."})
    monkeypatch.setenv("MAINTENANCE_MCP_URL", "http://127.0.0.1:9/mcp")
    assert client("tarik").get("/history/GH-03").status_code == 503


# --- Bot, avec une API Telegram simulée ---


class FakeTelegram(BaseRequest):
    """Répond comme api.telegram.org et garde les messages envoyés."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    @property
    def read_timeout(self) -> float:
        return 5.0

    async def initialize(self) -> None: ...

    async def shutdown(self) -> None: ...

    async def do_request(self, url: str, method: str, request_data: Any = None, **_: Any) -> tuple[int, bytes]:
        if "/file/" in url:
            return 200, png()
        name = url.rsplit("/", 1)[1]
        result: Any = True
        if name == "getMe":
            result = {"id": 1, "is_bot": True, "first_name": "MaintiDoc", "username": "maintidoc_test_bot"}
        elif name == "getFile":
            result = {"file_id": "f", "file_unique_id": "u", "file_path": "photos/1.jpg"}
        elif name == "sendMessage":
            self.sent.append(request_data.parameters)
            result = {"message_id": 1, "date": 0, "chat": {"id": 1, "type": "private"}, "text": "ok"}
        return 200, json.dumps({"ok": True, "result": result}).encode()


def talk(user_id: int, *inputs: Any, chat_type: str = "private") -> list[dict[str, Any]]:
    """Envoie des messages au bot, dans l'ordre. ("bouton", n) clique sur le n-ième bouton affiché."""

    async def run() -> list[dict[str, Any]]:
        telegram = FakeTelegram()
        application = ApplicationBuilder().token("1:TEST").request(telegram).get_updates_request(FakeTelegram()).updater(None).build()
        transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://api", headers={"Authorization": f"Bearer {BOT_KEY}"}) as http, application:
            application.bot_data["api"] = http
            bot.add_handlers(application)
            sender = {"id": user_id, "is_bot": False, "first_name": "Test"}
            for number, item in enumerate(inputs, start=1):
                message: dict[str, Any] = {"message_id": number, "date": 0, "chat": {"id": user_id, "type": chat_type}, "from": sender}
                if isinstance(item, tuple):
                    shown = [m for m in telegram.sent if "reply_markup" in m]
                    markup = shown[item[2]]["reply_markup"] if len(item) > 2 else shown[-1]["reply_markup"]
                    markup = json.loads(markup) if isinstance(markup, str) else markup
                    data = markup["inline_keyboard"][0][item[1]]["callback_data"]
                    update = {"callback_query": {"id": "1", "from": sender, "chat_instance": "1", "data": data, "message": message}}
                elif item == "photo":
                    size = {"file_id": "f", "file_unique_id": "u", "width": 20, "height": 20}
                    update = {"message": {**message, "photo": [size], "caption": "/analyze C'est quoi ?"}}
                else:
                    entity = {"type": "bot_command", "offset": 0, "length": len(item.split()[0])}
                    entities = [entity] if item.startswith("/") else []
                    update = {"message": {**message, "text": item, "entities": entities}}
                await application.process_update(Update.de_json({"update_id": number, **update}, application.bot))
        return telegram.sent

    return asyncio.run(run())


def texts(messages: list[dict[str, Any]]) -> list[str]:
    return [message["text"] for message in messages]


def test_bot_reads_and_asks(service: list[dict]) -> None:
    help_text, answer, free, past, opened = texts(talk(111, "/start", "/ask Et le démarreur ?", "Et le frein ?", "/history GH-03", "/tickets GH-03"))
    assert "/create_ticket" in help_text and "p. 13" in answer and "p. 13" in free
    assert "2026-03-12" in past and "fictives" in past and "Aucun ticket" in opened
    assert [c["question"] for c in service] == ["Et le démarreur ?", "Et le frein ?"]


def test_bot_photo_goes_to_analyze(service: list[dict]) -> None:
    assert "p. 13" in texts(talk(111, "photo"))[0]
    assert service[0]["question"] == "C'est quoi ?" and service[0]["image_path"]


def test_bot_ticket_is_created_only_after_the_button() -> None:
    request = "/create_ticket GH-03 le voyant orange reste allumé"
    draft, done, again = texts(talk(111, request, ("bouton", 0), ("bouton", 0)))
    assert "rien n'est encore créé" in draft and "Voyant orange" in draft
    assert "créé pour GH-03" in done and "Aucun brouillon" in again and ticket_count() == 1
    assert "annulé" in texts(talk(111, request, "/cancel"))[1] and ticket_count() == 1


def test_bot_blocks_strangers_groups_and_other_workshops(service: list[dict]) -> None:
    assert texts(talk(999, "/ask Et le démarreur ?")) == ["Ce compte Telegram n'est pas autorisé."]
    assert talk(111, "/ask Et le démarreur ?", "/history GH-03", chat_type="group") == []
    assert "hors de ton atelier" in texts(talk(222, "/history GH-03"))[0]
    assert "hors de ton atelier" in texts(talk(222, "/create_ticket GH-03 le voyant orange"))[0]
    assert "Aucun brouillon" in texts(talk(111, "/approve"))[0]
    assert service == [] and ticket_count() == 0


def test_bot_without_token_stops_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    with pytest.raises(SystemExit, match="BotFather"):
        bot.main()
