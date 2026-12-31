"""Recherche dans le manuel de la FAA : top 5 sur 13 questions, page attendue et contrôle d'accès."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from maintidoc import agent, config, retrieval

QUESTIONS = json.loads(
    (Path(__file__).resolve().parent / "questions_manuel.json").read_text(encoding="utf-8")
)
KIND_BY_CATEGORY = {"texte": "texte", "tableau": "tableau", "figure": "description_image"}

pytestmark = pytest.mark.usefixtures("manual_document_id")


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_expected_texts_are_on_the_expected_pages() -> None:
    assert [q["category"] for q in QUESTIONS] == ["texte"] * 6 + ["tableau"] * 3 + ["figure"] * 3 + ["texte"]
    with pymupdf.open(config.MANUAL_PDF_PATH) as doc:
        pages = [_flat(page.get_text()) for page in doc]
    missing = [q["id"] for q in QUESTIONS if q["expected_text"] not in pages[q["expected_page"] - 1]]
    assert missing == []


def test_benchmark_13_questions_top5() -> None:
    """Une question est réussie si le bon texte, à la bonne page et du bon type, est dans le top 5.

    La recherche est celle de l'agent : M13, en français, est aussi cherchée en anglais.
    """
    hits, details, ranks = 0, [], {}
    for item in QUESTIONS:
        _, results = agent.search_bilingual(item["query"])
        rank = next(
            (
                position
                for position, r in enumerate(results, start=1)
                if item["expected_text"] in _flat(r["content"])
                and r["page"] == item["expected_page"]
                and r["filename"] == config.MANUAL_PDF_PATH.name
                and r["kind"] == KIND_BY_CATEGORY[item["category"]]
            ),
            None,
        )
        hits += rank is not None
        ranks[item["id"]] = rank
        details.append(f"{item['id']} ({item['category']}): rang={rank} | {item['query']}")
    report = "\n".join([*details, f"Score top 5 : {hits}/{len(QUESTIONS)}"])
    print("\n" + report)
    assert hits >= 10, report
    assert ranks["M13"] is not None, report


def test_public_user_never_sees_the_manual() -> None:
    manual = config.MANUAL_PDF_PATH.name
    for item in QUESTIONS:
        public_text = retrieval.search_text(item["query"], k=20, user_level="public")
        public_images = retrieval.search_images(text=item["query"], k=20, user_level="public")
        assert manual not in {r["filename"] for r in public_text}
        assert not any("faa_amt" in str(value) for r in public_images for value in r.values())
    # Témoin : la même recherche trouve bien le manuel pour un technicien
    technician = retrieval.search_text(QUESTIONS[0]["query"], k=20, user_level="technicien")
    assert manual in {r["filename"] for r in technician}


def test_read_page_returns_the_whole_page_and_respects_access() -> None:
    manual = config.MANUAL_PDF_PATH.name
    found = retrieval.read_page(21, "faa_amt")
    assert {(r["filename"], r["page"]) for r in found} == {(manual, 21)}
    assert {"texte", "tableau", "description_image"} <= {r["kind"] for r in found}
    assert any("Return to starting point" in _flat(r["content"]) for r in found)
    # Sans document, une page peut exister dans plusieurs PDF
    assert len({r["filename"] for r in retrieval.read_page(3)}) == 2
    # Le manuel reste invisible pour un utilisateur public, même par numéro de page
    assert manual not in {r["filename"] for r in retrieval.read_page(3, user_level="public")}
    assert retrieval.read_page(21, "faa_amt", user_level="public") == []
    assert retrieval.read_page(999) == []


def test_lire_page_tool_asks_which_document_and_counts_its_calls() -> None:
    context = agent._TurnContext(max_calls=2)
    token = agent._turn_ctx_var.set(context)
    try:
        message, sources = agent.lire_page.func(3)
        assert "Several documents" in message and sources == []
        message, sources = agent.lire_page.func(21, "faa_amt")
        assert "Reference: (faa_amt_general_ch1.pdf, p. 21)" in message
        assert 1 <= len(sources) <= agent.MAX_PAGE_PASSAGES and context.relevant
        assert "limit (2) reached" in agent.lire_page.func(21, "faa_amt")[0]
    finally:
        agent._turn_ctx_var.reset(token)
