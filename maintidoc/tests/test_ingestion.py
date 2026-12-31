"""Tests T2 — Ingestion PDF, idempotence par SHA-256 sous noms distincts et tableaux."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pymupdf
import pytest
from llama_index.vector_stores.postgres import PGVectorStore
from PIL import Image

from maintidoc import config, db, ingestion


def _total_counts_for_doc(document_id: str) -> dict[str, int]:
    with db.get_connection() as conn:
        n_docs = conn.execute(
            "SELECT COUNT(*) FROM documents WHERE document_id = %s;",
            (document_id,),
        ).fetchone()[0]
        n_chunks = conn.execute(
            f"SELECT COUNT(*) FROM {config.PGVECTOR_DATA_TABLE} WHERE metadata_->>'document_id' = %s;",
            (document_id,),
        ).fetchone()[0]
        n_imgs = conn.execute(
            "SELECT COUNT(*) FROM images_clip WHERE document_id = %s;",
            (document_id,),
        ).fetchone()[0]
    return {
        "documents": int(n_docs),
        "chunks": int(n_chunks),
        "images_clip": int(n_imgs),
    }


def test_ingest_default_pdf_counts_and_tables() -> None:
    res = ingestion.ingest_pdf(config.DEFAULT_PDF_PATH)
    assert res["n_pages"] == 11
    assert res["n_texte"] >= 30
    assert res["n_tableau"] == 3
    assert res["table_pages"] == [6, 8, 9]
    assert res["n_images"] == 3
    assert res["n_descriptions"] == 3

    # Vérification directe en SQL des pages des tableaux et de la présence des 3 kinds
    with db.get_connection() as conn:
        tab_pages = [
            int(r[0])
            for r in conn.execute(
                f"""
                SELECT (metadata_->>'page')::int
                FROM {config.PGVECTOR_DATA_TABLE}
                WHERE metadata_->>'document_id' = %s
                  AND metadata_->>'kind' = 'tableau'
                ORDER BY 1;
                """,
                (res["document_id"],),
            ).fetchall()
        ]
        assert tab_pages == [6, 8, 9]

        kinds = {
            r[0]
            for r in conn.execute(
                f"""
                SELECT DISTINCT metadata_->>'kind'
                FROM {config.PGVECTOR_DATA_TABLE}
                WHERE metadata_->>'document_id' = %s;
                """,
                (res["document_id"],),
            ).fetchall()
        }
        assert kinds == {"texte", "tableau", "description_image"}


def test_idempotence_same_pdf_under_different_filename(tmp_path: Path) -> None:
    """Impératif #2 : deux copies du même PDF sous des noms différents ne doublent pas les lignes."""
    res1 = ingestion.ingest_pdf(config.DEFAULT_PDF_PATH)
    doc_id = res1["document_id"]
    counts_1 = _total_counts_for_doc(doc_id)
    global_before = db.get_database_stats()

    renamed_copy = tmp_path / "copie_renommee_transformer.pdf"
    shutil.copy2(config.DEFAULT_PDF_PATH, renamed_copy)

    try:
        res2 = ingestion.ingest_pdf(renamed_copy)
        assert res2["document_id"] == doc_id
        counts_2 = _total_counts_for_doc(doc_id)
        global_after_rename = db.get_database_stats()

        assert counts_2 == counts_1
        assert global_after_rename["n_documents"] == global_before["n_documents"]
        assert global_after_rename["n_texte"] == global_before["n_texte"]
        assert global_after_rename["n_tableau"] == global_before["n_tableau"]
        assert global_after_rename["n_description_image"] == global_before["n_description_image"]
        assert global_after_rename["n_images_clip"] == global_before["n_images_clip"]
    finally:
        # Restaure le nom de fichier canonique "attention is all you need.pdf"
        res3 = ingestion.ingest_pdf(config.DEFAULT_PDF_PATH)
        assert res3["document_id"] == doc_id
        assert _total_counts_for_doc(doc_id) == counts_1


def _snapshot(document_id: str) -> dict[str, list[tuple]]:
    """Contenu exact des 3 tables : id auto-incrémenté et date prouvent que ce sont les mêmes lignes."""
    with db.get_connection() as conn:
        return {
            "documents": conn.execute(
                "SELECT document_id, version, ingested_at FROM documents WHERE document_id = %s;",
                (document_id,),
            ).fetchall(),
            "chunks": conn.execute(
                f"""
                SELECT id, text, metadata_->>'version' FROM {config.PGVECTOR_DATA_TABLE}
                WHERE metadata_->>'document_id' = %s ORDER BY id;
                """,
                (document_id,),
            ).fetchall(),
            "images_clip": conn.execute(
                "SELECT image_id, version FROM images_clip WHERE document_id = %s ORDER BY image_id;",
                (document_id,),
            ).fetchall(),
        }


def test_failed_reindex_keeps_previous_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Une réindexation qui échoue pendant l'ajout laisse l'ancienne version intacte."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "orange").save(buffer, format="PNG")
    pdf_path = tmp_path / "note_atomicite_test.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Fiche de test. Couple de serrage : 42 Nm.")
    page.insert_image(pymupdf.Rect(72, 150, 200, 278), stream=buffer.getvalue())
    doc.save(pdf_path)
    doc.close()
    monkeypatch.setattr(ingestion.vision, "describe_image", lambda _path: "test label")

    document_id = ingestion.ingest_pdf(pdf_path, version="v1")["document_id"]
    image_dir = config.IMAGES_DIR / document_id[:16]
    try:
        before = _snapshot(document_id)
        files_before = sorted(p.name for p in image_dir.iterdir())
        assert [len(before[t]) for t in ("documents", "chunks", "images_clip")] == [1, 2, 1]
        assert len(files_before) == 1

        real_add = PGVectorStore.add

        def add_then_fail(self: PGVectorStore, nodes: list, **kwargs: object) -> list[str]:
            real_add(self, nodes, **kwargs)
            raise RuntimeError("panne simulée pendant l'ajout")

        with monkeypatch.context() as patch:
            patch.setattr(PGVectorStore, "add", add_then_fail)
            with pytest.raises(RuntimeError, match="panne simulée"):
                ingestion.ingest_pdf(pdf_path, version="v2")
        assert _snapshot(document_id) == before
        assert sorted(p.name for p in image_dir.iterdir()) == files_before

        # Sans panne, la même réindexation remplace bien l'ancienne version, sans doublon
        ingestion.ingest_pdf(pdf_path, version="v2")
        after = _snapshot(document_id)
        assert [len(after[t]) for t in after] == [len(before[t]) for t in before]
        assert {row[2] for row in after["chunks"]} == {"v2"}
    finally:
        with db.get_connection() as conn:
            with conn.transaction():
                db.purge_document(conn, document_id)
        shutil.rmtree(image_dir, ignore_errors=True)
