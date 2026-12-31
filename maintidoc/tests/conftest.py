"""Réglages communs : les tests écrits pour l'article gardent l'article et leurs images de test."""

from __future__ import annotations

import pytest

from maintidoc import config, db, ingestion

ARTICLE_TEST_FILES = {"test_ingestion.py", "test_retrieval.py", "test_agent.py"}


@pytest.fixture(scope="module", autouse=True)
def _article_as_default_pdf(request: pytest.FixtureRequest):
    """Le PDF par défaut est devenu le manuel ; ces tests de non-régression portent sur l'article."""
    with pytest.MonkeyPatch.context() as patch:
        if request.path.name in ARTICLE_TEST_FILES:
            patch.setattr(config, "DEFAULT_PDF_PATH", config.ARTICLE_PDF_PATH)
        yield


@pytest.fixture(autouse=True)
def _small_test_image(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ce test porte sur l'atomicité et utilise une image de 64 px, que le filtre écarterait."""
    if request.node.name == "test_failed_reindex_keeps_previous_version":
        monkeypatch.setattr(ingestion, "MIN_IMAGE_SIDE", 64)


@pytest.fixture(scope="session")
def manual_document_id() -> str:
    """Identifiant du manuel de la FAA, indexé si nécessaire."""
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT document_id FROM documents WHERE filename = %s;", (config.MANUAL_PDF_PATH.name,)
        ).fetchone()
    if row:
        return row[0]
    summary = ingestion.ingest_pdf(
        config.MANUAL_PDF_PATH, access_level=config.default_access_level(config.MANUAL_PDF_PATH)
    )
    return summary["document_id"]
