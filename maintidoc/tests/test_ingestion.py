"""Tests T2 — Ingestion PDF, idempotence par SHA-256 sous noms distincts et tableaux."""

from __future__ import annotations

import shutil
from pathlib import Path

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
