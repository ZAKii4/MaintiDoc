"""Connexion PostgreSQL / pgvector, initialisation idempotente du schéma et helpers SQL."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse, urlunparse

import psycopg
from llama_index.vector_stores.postgres import PGVectorStore
from pgvector.psycopg import register_vector
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from maintidoc import config


def _sqlalchemy_urls(dsn: str | None = None) -> tuple[str, str]:
    """Construit les URLs SQLAlchemy synchrone (psycopg2) et asynchrone (asyncpg)."""
    raw = dsn or config.MAINTIDOC_DSN
    parsed = urlparse(raw)
    sync_url = urlunparse(parsed._replace(scheme="postgresql+psycopg2"))
    async_url = urlunparse(parsed._replace(scheme="postgresql+asyncpg"))
    return sync_url, async_url


def get_connection(
    dsn: str | None = None,
    *,
    autocommit: bool = False,
    register_pgvector: bool = True,
) -> psycopg.Connection:
    """Ouvre une connexion psycopg et enregistre le type pgvector si demandé."""
    conn = psycopg.connect(dsn or config.MAINTIDOC_DSN, autocommit=autocommit)
    if register_pgvector:
        register_vector(conn)
    return conn


def get_pg_vector_store(
    *,
    perform_setup: bool = False,
    dsn: str | None = None,
    connection: Connection | None = None,
) -> PGVectorStore:
    """Instancie le PGVectorStore LlamaIndex (1024 dim, JSONB, index HNSW cosinus).

    Avec `connection`, le store écrit dans la transaction déjà ouverte sur cette connexion.
    """
    sync_url, async_url = _sqlalchemy_urls(dsn)
    # Important : passer un nouveau dict hnsw_kwargs car PGVectorStore._create_hnsw_index fait .pop()
    hnsw_kwargs = {
        "hnsw_m": 16,
        "hnsw_ef_construction": 64,
        "hnsw_ef_search": 40,
        "hnsw_dist_method": "vector_cosine_ops",
    }
    return PGVectorStore(
        connection_string=sync_url,
        async_connection_string=async_url,
        table_name=config.PGVECTOR_TABLE,
        schema_name="public",
        embed_dim=config.TEXT_EMBED_DIM,
        perform_setup=perform_setup,
        use_jsonb=True,
        hnsw_kwargs=hnsw_kwargs,
        initialization_fail_on_error=True,
        engine=connection,
        # PGVectorStore exige les deux moteurs ensemble ; celui-ci ne se connecte jamais
        async_engine=create_async_engine(async_url) if connection is not None else None,
    )


@contextmanager
def document_transaction(
    dsn: str | None = None,
) -> Iterator[tuple[psycopg.Connection, PGVectorStore]]:
    """Ouvre une transaction unique partagée par le SQL direct (psycopg) et PGVectorStore.

    PGVectorStore.add() appelle commit(), mais sa session SQLAlchemy est liée ici à une connexion
    dont la transaction est déjà ouverte : seul ce bloc valide, ou annule tout en cas d'erreur.
    """
    url = urlunparse(urlparse(dsn or config.MAINTIDOC_DSN)._replace(scheme="postgresql+psycopg"))
    engine = create_engine(url, poolclass=NullPool)
    with engine.begin() as sa_conn:
        conn = sa_conn.connection.driver_connection
        register_vector(conn)
        yield conn, get_pg_vector_store(dsn=dsn, connection=sa_conn)


def init_schema(dsn: str | None = None) -> None:
    """Initialise de façon idempotente l'extension pgvector et toutes les tables MaintiDoc."""
    with get_connection(dsn, autocommit=True, register_pgvector=False) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
              document_id text PRIMARY KEY,
              filename text NOT NULL,
              n_pages int NOT NULL,
              version text NOT NULL DEFAULT 'v1',
              access_level text NOT NULL DEFAULT 'public'
                CHECK (access_level IN ('public', 'technicien', 'responsable')),
              ingested_at timestamptz NOT NULL DEFAULT now()
            );
            """
        )
        conn.execute(
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS version text NOT NULL DEFAULT 'v1';"
        )
        conn.execute(
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS access_level text NOT NULL DEFAULT 'public';"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS images_clip (
              image_id text PRIMARY KEY,
              document_id text NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
              page int NOT NULL,
              chemin text NOT NULL,
              legende text,
              description text,
              version text NOT NULL DEFAULT 'v1',
              access_level text NOT NULL DEFAULT 'public'
                CHECK (access_level IN ('public', 'technicien', 'responsable')),
              source text,
              embedding vector(512) NOT NULL
            );
            """
        )
        conn.execute(
            "ALTER TABLE images_clip ADD COLUMN IF NOT EXISTS version text NOT NULL DEFAULT 'v1';"
        )
        conn.execute(
            "ALTER TABLE images_clip ADD COLUMN IF NOT EXISTS access_level text NOT NULL DEFAULT 'public';"
        )
        conn.execute(
            "ALTER TABLE images_clip ADD COLUMN IF NOT EXISTS source text;"
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS images_clip_hnsw
              ON images_clip USING hnsw (embedding vector_cosine_ops);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS images_clip_doc_idx
              ON images_clip (document_id);
            """
        )

    # Initialisation idempotente de la table LlamaIndex public.data_maintidoc_chunks
    store = get_pg_vector_store(perform_setup=True, dsn=dsn)
    store._initialize()

    with get_connection(dsn, autocommit=True) as conn:
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {config.PGVECTOR_DATA_TABLE}_doc_id_idx
              ON {config.PGVECTOR_DATA_TABLE} ((metadata_->>'document_id'));
            """
        )
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {config.PGVECTOR_DATA_TABLE}_kind_idx
              ON {config.PGVECTOR_DATA_TABLE} ((metadata_->>'kind'));
            """
        )
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {config.PGVECTOR_DATA_TABLE}_access_idx
              ON {config.PGVECTOR_DATA_TABLE} ((metadata_->>'access_level'));
            """
        )


def purge_document(conn: psycopg.Connection, document_id: str) -> None:
    """Supprime toutes les entrées liées à un document_id (SHA-256), jamais par nom de fichier."""
    conn.execute(
        f"DELETE FROM {config.PGVECTOR_DATA_TABLE} WHERE metadata_->>'document_id' = %s;",
        (document_id,),
    )
    conn.execute(
        "DELETE FROM images_clip WHERE document_id = %s;",
        (document_id,),
    )
    conn.execute(
        "DELETE FROM documents WHERE document_id = %s;",
        (document_id,),
    )


def get_database_stats(dsn: str | None = None) -> dict[str, Any]:
    """Retourne l'état courant de la base (documents et comptages par type)."""
    with get_connection(dsn) as conn:
        docs = [
            {
                "document_id": row[0],
                "filename": row[1],
                "n_pages": row[2],
                "version": row[3],
                "access_level": row[4],
                "ingested_at": row[5].isoformat() if row[5] else None,
            }
            for row in conn.execute(
                """
                SELECT document_id, filename, n_pages, version, access_level, ingested_at
                FROM documents
                ORDER BY ingested_at DESC;
                """
            ).fetchall()
        ]
        kind_counts = {"texte": 0, "tableau": 0, "description_image": 0}
        for kind, cnt in conn.execute(
            f"""
            SELECT metadata_->>'kind' AS kind, COUNT(*)
            FROM {config.PGVECTOR_DATA_TABLE}
            GROUP BY metadata_->>'kind';
            """
        ).fetchall():
            if kind in kind_counts:
                kind_counts[kind] = int(cnt)
        n_images = int(
            conn.execute("SELECT COUNT(*) FROM images_clip;").fetchone()[0]
        )

    return {
        "documents": docs,
        "n_documents": len(docs),
        "n_texte": kind_counts["texte"],
        "n_tableau": kind_counts["tableau"],
        "n_description_image": kind_counts["description_image"],
        "n_images_clip": n_images,
    }
