"""Tests T3 — Recherche PGVector (top-5 sur 17 questions), auto-similarité CLIP et filtrage d'accès."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

from maintidoc import config, db, ingestion, retrieval

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.json"


@pytest.fixture(scope="module", autouse=True)
def _ensure_default_pdf_indexed() -> None:
    stats = db.get_database_stats()
    if stats["n_documents"] == 0:
        ingestion.ingest_pdf(config.DEFAULT_PDF_PATH)


def test_benchmark_17_questions_top5() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    assert len(questions) == 17

    hits_top5 = 0
    details: list[str] = []
    for item in questions:
        results = retrieval.search_text(item["query"], k=5)
        rank = next(
            (
                idx
                for idx, r in enumerate(results, start=1)
                if re.search(item["expected_pattern"], r["content"], flags=re.IGNORECASE)
            ),
            None,
        )
        if rank is not None and rank <= 5:
            hits_top5 += 1
        details.append(f"{item['id']} ({item['category']}): rank={rank} | {item['query']}")

    print("\n" + "\n".join(details))
    print(f"Score top-5 : {hits_top5}/{len(questions)}")
    assert hits_top5 >= 13, f"Attendu >= 13/17 dans le top 5, obtenu {hits_top5}/17\n" + "\n".join(details)


def test_image_self_retrieval_page3_and_xor() -> None:
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT image_id, chemin FROM images_clip WHERE page = 3 LIMIT 1;"
        ).fetchone()
    assert row is not None, "Aucune image page 3 trouvée dans images_clip."
    expected_id, rel_path = row[0], row[1]

    results = retrieval.search_images(image=config.PROJECT_ROOT / rel_path, k=3)
    assert len(results) >= 1
    assert results[0]["image_id"] == expected_id
    assert results[0]["page"] == 3
    assert results[0]["score"] >= 0.99

    with pytest.raises(ValueError):
        retrieval.search_images(text=None, image=None)
    with pytest.raises(ValueError):
        retrieval.search_images(text="architecture", image=config.PROJECT_ROOT / rel_path)


def test_access_level_filtering_in_sql(tmp_path: Path) -> None:
    """SPEC.md §8.1 : un document 'responsable' est invisible avec user_level='technicien'."""
    secret_pdf = tmp_path / "manuel_confidentiel_responsable.pdf"
    secret_token = "PROTOCOLE_CRITIQUE_SOUPAPE_ZX940_CONFIDENTIEL"

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 100),
        f"Maintenance niveau responsable uniquement.\nCode secret : {secret_token}.\nCouple max : 480 Nm.",
    )
    doc.save(secret_pdf)
    doc.close()

    ingested = ingestion.ingest_pdf(
        secret_pdf,
        version="v2.1",
        access_level="responsable",
    )
    secret_doc_id = ingested["document_id"]

    try:
        res_public = retrieval.search_text(secret_token, k=5, user_level="public")
        res_tech = retrieval.search_text(secret_token, k=5, user_level="technicien")
        res_resp = retrieval.search_text(secret_token, k=5, user_level="responsable")

        assert all(r["document_id"] != secret_doc_id for r in res_public)
        assert all(r["document_id"] != secret_doc_id for r in res_tech)
        assert any(
            r["document_id"] == secret_doc_id
            and r["version"] == "v2.1"
            and r["access_level"] == "responsable"
            and secret_token in r["content"]
            for r in res_resp
        )
    finally:
        with db.get_connection() as conn:
            with conn.transaction():
                db.purge_document(conn, secret_doc_id)
