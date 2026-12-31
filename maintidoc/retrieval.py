"""Fonctions pures de recherche vectorielle PostgreSQL / pgvector avec filtrage d'accès SQL."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from maintidoc import config, db, embeddings

_KIND_ALIASES: dict[str, str] = {
    "texte": "texte",
    "tableau": "tableau",
    "image": "description_image",
    "description_image": "description_image",
}


def _normalize_kinds(kinds: Sequence[str] | None) -> list[str] | None:
    if kinds is None:
        return None
    normalized: list[str] = []
    for raw in kinds:
        key = (raw or "").strip().lower()
        if not key:
            continue
        if key not in _KIND_ALIASES:
            raise ValueError(
                f"Type de fragment inconnu : {raw!r}.Attendu parmi {tuple(_KIND_ALIASES)}."
            )
        mapped = _KIND_ALIASES[key]
        if mapped not in normalized:
            normalized.append(mapped)
    return normalized or None


def _vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.10f}" for x in vec) + "]"


def search_text(
    query: str,
    kinds: Sequence[str] | None = None,
    k: int = 5,
    *,
    user_level: str = config.DEFAULT_USER_ACCESS_LEVEL,
    dsn: str | None = None,
) -> list[dict[str, Any]]:
    """Recherche cosinus dans PGVector (texte, tableaux, descriptions d'images) filtrée côté SQL."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise ValueError("La requête textuelle ne peut pas être vide.")
    if k < 1:
        raise ValueError("Le paramètre k doit être >= 1.")

    allowed_levels = config.allowed_access_levels(user_level)
    mapped_kinds = _normalize_kinds(kinds)
    q_vec = _vector_literal(embeddings.embed_text_query(clean_query))

    sql = f"""
        SELECT
          c.node_id,
          c.metadata_->>'kind' AS kind,
          (c.metadata_->>'page')::int AS page,
          1 - (c.embedding <=> %s::vector) AS score,
          c.text AS content,
          c.metadata_->>'document_id' AS document_id,
          COALESCE(c.metadata_->>'filename', c.metadata_->>'source', 'document.pdf') AS filename,
          COALESCE(c.metadata_->>'version', 'v1') AS version,
          COALESCE(c.metadata_->>'access_level', 'public') AS access_level,
          c.metadata_->>'image_id' AS image_id,
          COALESCE(c.metadata_->>'chemin', img.chemin) AS chemin,
          img.legende AS legende,
          img.description AS description
        FROM {config.PGVECTOR_DATA_TABLE} AS c
        LEFT JOIN images_clip AS img
          ON img.image_id = c.metadata_->>'image_id'
        WHERE COALESCE(c.metadata_->>'access_level', 'public') = ANY(%s)
    """
    params: list[Any] = [q_vec, allowed_levels]
    if mapped_kinds is not None:
        sql += "  AND c.metadata_->>'kind' = ANY(%s)\n"
        params.append(mapped_kinds)
    sql += """
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s;
    """
    params.extend([q_vec, int(k)])

    with db.get_connection(dsn) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()

    return [
        {
            "id": row[0],
            "kind": row[1],
            "page": int(row[2]) if row[2] is not None else 1,
            "score": float(row[3]),
            "content": row[4],
            "document_id": row[5],
            "filename": row[6],
            "version": row[7],
            "access_level": row[8],
            "image_id": row[9],
            "chemin": row[10],
            "legende": row[11],
            "description": row[12],
        }
        for row in rows
    ]


def read_page(
    page: int,
    document: str = "",
    *,
    user_level: str = config.DEFAULT_USER_ACCESS_LEVEL,
    dsn: str | None = None,
) -> list[dict[str, Any]]:
    """Tous les fragments indexés d'une page, dans l'ordre de lecture, filtrés côté SQL.

    document est un nom de fichier, ou une partie de ce nom. Le score vaut None : la page est
    demandée par son numéro, elle n'est pas comparée à une question.
    """
    sql = f"""
        SELECT
          c.node_id, c.metadata_->>'kind', (c.metadata_->>'page')::int, c.text,
          c.metadata_->>'document_id',
          COALESCE(c.metadata_->>'filename', c.metadata_->>'source', 'document.pdf') AS filename,
          COALESCE(c.metadata_->>'version', 'v1'),
          COALESCE(c.metadata_->>'access_level', 'public'),
          c.metadata_->>'image_id', COALESCE(c.metadata_->>'chemin', img.chemin),
          img.legende, img.description
        FROM {config.PGVECTOR_DATA_TABLE} AS c
        LEFT JOIN images_clip AS img ON img.image_id = c.metadata_->>'image_id'
        WHERE COALESCE(c.metadata_->>'access_level', 'public') = ANY(%s)
          AND (c.metadata_->>'page')::int = %s
          AND strpos(lower(COALESCE(c.metadata_->>'filename', c.metadata_->>'source', '')), %s) > 0
        ORDER BY filename, c.id;
    """
    levels = config.allowed_access_levels(user_level)
    with db.get_connection(dsn) as conn:
        rows = conn.execute(sql, (levels, int(page), document.strip().lower())).fetchall()
    keys = (
        "id", "kind", "page", "content", "document_id", "filename", "version", "access_level",
        "image_id", "chemin", "legende", "description",
    )  # fmt: skip
    return [{**dict(zip(keys, row)), "score": None} for row in rows]


def search_images(
    text: str | None = None,
    image: str | Path | None = None,
    k: int = 3,
    *,
    user_level: str = config.DEFAULT_USER_ACCESS_LEVEL,
    dsn: str | None = None,
) -> list[dict[str, Any]]:
    """Recherche cosinus CLIP dans images_clip (XOR strict texte / chemin d'image), filtrée côté SQL."""
    has_text = text is not None and bool(str(text).strip())
    has_image = image is not None and bool(str(image).strip())
    if has_text == has_image:
        raise ValueError("Fournir exactement un argument : soit 'text', soit 'image' (XOR).")
    if k < 1:
        raise ValueError("Le paramètre k doit être >= 1.")

    allowed_levels = config.allowed_access_levels(user_level)
    if has_text:
        clip_vec = embeddings.embed_clip_texts([str(text).strip()])[0]
    else:
        img_path = Path(str(image)).expanduser()
        if not img_path.is_absolute():
            candidate = config.PROJECT_ROOT / img_path
            if candidate.is_file():
                img_path = candidate
        if not img_path.is_file():
            raise FileNotFoundError(f"Image requête introuvable : {image}")
        clip_vec = embeddings.embed_image(img_path)

    q_vec = _vector_literal(clip_vec)
    sql = """
        SELECT
          i.image_id,
          i.page,
          1 - (i.embedding <=> %s::vector) AS score,
          i.document_id,
          COALESCE(i.source, d.filename) AS filename,
          i.version,
          i.access_level,
          i.chemin,
          i.legende,
          i.description
        FROM images_clip AS i
        JOIN documents AS d ON d.document_id = i.document_id
        WHERE i.access_level = ANY(%s)
        ORDER BY i.embedding <=> %s::vector ASC
        LIMIT %s;
    """
    with db.get_connection(dsn) as conn:
        rows = conn.execute(sql, (q_vec, allowed_levels, q_vec, int(k))).fetchall()

    return [
        {
            "id": row[0],
            "image_id": row[0],
            "kind": "image",
            "page": int(row[1]),
            "score": float(row[2]),
            "content": (
                f"{row[8] or ''}\nLabels (VLM): {row[9] or ''}".strip()
                or f"Figure p. {row[1]}"
            ),
            "document_id": row[3],
            "filename": row[4],
            "version": row[5],
            "access_level": row[6],
            "chemin": row[7],
            "legende": row[8] or "",
            "description": row[9] or "",
        }
        for row in rows
    ]
