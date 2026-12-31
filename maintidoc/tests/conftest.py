"""Réglages communs : les tests écrits pour l'article gardent l'article et leurs images de test."""

from __future__ import annotations

import hashlib
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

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


@pytest.fixture(scope="session", autouse=True)
def _clean_up_test_data(tmp_path_factory: pytest.TempPathFactory):
    """Retire de la base et du disque les documents indexés par les tests, même après un échec.

    Seuls les documents absents avant les tests, et indexés par eux, sont supprimés. L'article et
    le manuel restent. Le journal de l'agent est écrit dans un dossier temporaire.
    """
    with db.get_connection() as conn:
        before = {row[0] for row in conn.execute("SELECT document_id FROM documents;").fetchall()}
    folders_before = {path.name for path in config.IMAGES_DIR.glob("*")}
    created: set[str] = set()
    real_ingest = ingestion.ingest_pdf

    def recording_ingest(pdf_path: str | Path, *args: object, **kwargs: object) -> dict:
        source = Path(pdf_path).read_bytes()
        provided = {p.read_bytes() for p in (config.ARTICLE_PDF_PATH, config.MANUAL_PDF_PATH)}
        if source not in provided:
            created.add(hashlib.sha256(source).hexdigest())
        return real_ingest(pdf_path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ingestion, "ingest_pdf", recording_ingest)
        patch.setattr(config, "AGENT_LOG_PATH", tmp_path_factory.mktemp("logs") / "agent.jsonl")
        yield
    for document_id in created - before:
        with db.get_connection() as conn, conn.transaction():
            db.purge_document(conn, document_id)
        folder = config.IMAGES_DIR / document_id[:16]
        if folder.name not in folders_before:
            shutil.rmtree(folder, ignore_errors=True)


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


@pytest.fixture(scope="module")
def mcp_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Vrai serveur MCP sur un port libre, avec une base temporaire et un secret de test."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MAINTENANCE_DB", str(tmp_path_factory.mktemp("mcp") / "test.sqlite"))
        patch.setenv("MAINTIDOC_SECRET", "secret-de-test-uniquement-0123456789")
        patch.setenv("MAINTENANCE_MCP_URL", f"http://127.0.0.1:{port}/mcp")
        from maintenance import base
        from maintenance.serveur import build_server

        base.initialize()
        app = build_server("127.0.0.1", port).streamable_http_app()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            assert thread.is_alive(), "le serveur MCP n'a pas démarré"
            time.sleep(0.05)
        yield f"http://127.0.0.1:{port}/mcp"
        server.should_exit = True
        thread.join(5)
