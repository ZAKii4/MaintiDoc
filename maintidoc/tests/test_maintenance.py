"""Service de maintenance fictif : droits et approbation, sans LLM ni réseau."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from maintenance import base, jetons

TICKET = ("GH-03", "Voyant orange", "Le voyant orange reste allumé.")


@pytest.fixture(autouse=True)
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAINTENANCE_DB", str(tmp_path / "test.sqlite"))
    monkeypatch.setenv("MAINTIDOC_SECRET", "secret-de-test-uniquement-0123456789")
    base.initialize()


def approve(user: str = "tarik", ticket: tuple[str, str, str] = TICKET, **options: int) -> str:
    return jetons.issue_approval(user, jetons.content_hash(*ticket), **options)


def refused(user: str, ticket: tuple[str, str, str], token: str) -> str:
    before = count()
    with pytest.raises(base.ServiceError) as error:
        base.create_ticket(user, *ticket, token)
    assert count() == before, "un refus ne doit rien écrire"
    return error.value.code


def count() -> int:
    with base.connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]


def test_approved_ticket_is_created_and_visible() -> None:
    created = base.create_ticket("tarik", *TICKET, approve())
    tickets = base.open_tickets("tarik", "GH-03")["tickets"]
    assert [(t["id"], t["titre"], t["cree_par"]) for t in tickets] == [(created["ticket_id"], TICKET[1], "tarik")]


def test_no_ticket_without_a_valid_approval() -> None:
    forged = approve()[:-4] + "AAAA"
    for token in ("", "nimporte.quoi", forged, jetons.issue_identity("tarik"), approve(ttl=-1)):
        assert refused("tarik", TICKET, token) == "approbation_invalide"


def test_replayed_token_is_refused_and_gives_the_existing_ticket() -> None:
    token = approve()
    created = base.create_ticket("tarik", *TICKET, token)
    with pytest.raises(base.ServiceError) as error:
        base.create_ticket("tarik", *TICKET, token)
    assert (error.value.code, error.value.ticket_id) == ("jeton_deja_utilise", created["ticket_id"])
    assert count() == 1


def test_content_changed_after_approval_is_refused() -> None:
    for changed in (("GE-01", *TICKET[1:]), (TICKET[0], "Autre titre", TICKET[2]), (*TICKET[:2], TICKET[2] + " ")):
        assert refused("tarik", changed, approve()) == "contenu_modifie"


def test_users_without_the_right_are_blocked() -> None:
    assert refused("lina", TICKET, approve("lina")) == "role_insuffisant"
    assert refused("nora", TICKET, approve("nora")) == "acces_refuse"
    assert refused("samir", TICKET, approve("tarik")) == "approbation_autre_utilisateur"
    assert refused("inconnu", TICKET, approve("inconnu")) == "utilisateur_inconnu"
    for read in (base.equipment_history, base.open_tickets):
        with pytest.raises(base.ServiceError, match="introuvable ou hors de ton atelier"):
            read("nora", "GH-03")


def test_simultaneous_calls_create_one_ticket() -> None:
    def create(token: str) -> str:
        try:
            base.create_ticket("tarik", *TICKET, token)
            return "créé"
        except base.ServiceError as error:
            return error.code

    token = approve()
    with ThreadPoolExecutor(8) as pool:
        same_token = list(pool.map(create, [token] * 8))
    assert sorted(same_token) == ["créé"] + ["jeton_deja_utilise"] * 7
    # Deux approbations du même contenu : toujours un seul ticket ouvert
    assert create(approve()) == "ticket_existant" and count() == 1


def test_missing_or_short_secret_stops_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    for value in ("", "court"):
        monkeypatch.setenv("MAINTIDOC_SECRET", value)
        with pytest.raises(RuntimeError, match="MAINTIDOC_SECRET"):
            jetons.issue_identity("tarik")
