"""Pipeline d'ingestion PDF -> LlamaIndex + PyMuPDF (tableaux/images) + VLM -> PostgreSQL / PGVector."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Callable

import pymupdf
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.readers.file import PyMuPDFReader
from PIL import Image

from maintidoc import config, db, embeddings, vision

ProgressCallback = Callable[[str, float], None]


def _notify(cb: ProgressCallback | None, message: str, fraction: float) -> None:
    if cb is not None:
        cb(message, max(0.0, min(1.0, fraction)))


def _extract_image_rgb(doc: pymupdf.Document, xref: int, smask: int) -> Image.Image:
    """Extrait une image du PDF et compose son masque alpha éventuel sur fond blanc."""
    pix = pymupdf.Pixmap(doc, xref)
    if smask:
        pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, smask))
    rgba = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGBA")
    white_bg = Image.new("RGBA", rgba.size, "white")
    white_bg.alpha_composite(rgba)
    return white_bg.convert("RGB")


def _extract_captions(page: pymupdf.Page, prefix: str) -> str:
    """Récupère les blocs de légende débutant par 'Figure N:' ou 'Table N:' sur une page."""
    pattern = rf"^{re.escape(prefix)}\s+\d+\s*:"
    matches: list[str] = []
    for block in page.get_text("blocks"):
        raw = block[4].strip()
        if re.match(pattern, raw):
            matches.append(" ".join(raw.split()))
    return "\n".join(matches)


def _table_to_markdown(table: Any) -> str:
    """Convertit un tableau PyMuPDF en Markdown propre en déroulant les sous-lignes fusionnées."""
    rows = table.extract() or []
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    if ncols == 0:
        return ""

    expanded: list[list[str]] = []
    for r_idx, row in enumerate(rows):
        padded = [str(c).strip() if c is not None else "" for c in row] + [""] * (ncols - len(row))
        if r_idx == 0:
            expanded.append([" ".join(cell.split()) for cell in padded])
            continue
        split_cells = [
            [line.strip() for line in cell.splitlines() if line.strip()]
            for cell in padded
        ]
        n_sub = len(split_cells[0])
        if n_sub > 1 and all(len(sc) <= n_sub for sc in split_cells[1:]):
            for s_idx in range(n_sub):
                sub_row: list[str] = []
                for sc in split_cells:
                    if len(sc) == n_sub:
                        sub_row.append(" ".join(sc[s_idx].split()))
                    elif len(sc) == 1 and s_idx == 0:
                        sub_row.append(" ".join(sc[0].split()))
                    elif s_idx < len(sc):
                        sub_row.append(" ".join(sc[s_idx].split()))
                    else:
                        sub_row.append("")
                expanded.append(sub_row)
        else:
            expanded.append(
                [" / ".join(" ".join(x.split()) for x in sc) for sc in split_cells]
            )

    lines = [
        "| " + " | ".join(expanded[0]) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in expanded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _make_text_node(node_id: str, text: str, metadata: dict[str, Any]) -> TextNode:
    """Crée un TextNode LlamaIndex lié à document_id (ref_doc_id) sans polluer l'embedding."""
    keys = list(metadata.keys())
    doc_id = str(metadata["document_id"])
    return TextNode(
        id_=node_id,
        text=text,
        metadata=metadata,
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id)},
        excluded_embed_metadata_keys=keys,
        excluded_llm_metadata_keys=keys,
    )


def ingest_pdf(
    path: str | Path,
    progress_cb: ProgressCallback | None = None,
    *,
    version: str = config.DEFAULT_DOC_VERSION,
    access_level: str = config.DEFAULT_DOC_ACCESS_LEVEL,
    dsn: str | None = None,
) -> dict[str, Any]:
    """Ingère de façon idempotente un PDF (texte, tableaux, figures CLIP + descriptions VLM)."""
    pdf_path = Path(path).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Fichier PDF introuvable : {pdf_path}")

    access_lvl = config.validate_access_level(access_level)
    doc_version = (version or config.DEFAULT_DOC_VERSION).strip() or config.DEFAULT_DOC_VERSION
    filename = pdf_path.name

    config.ensure_Runtime_dirs()
    db.init_schema(dsn=dsn)

    _notify(progress_cb, "Calcul de l'identifiant SHA-256 du PDF...", 0.05)
    document_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    # 1. Extraction texte par page via LlamaIndex PyMuPDFReader + découpage SentenceSplitter
    _notify(progress_cb, "Extraction du texte par page avec LlamaIndex...", 0.12)
    reader = PyMuPDFReader()
    page_docs = reader.load_data(file_path=str(pdf_path))
    n_pages = len(page_docs)
    for pdoc in page_docs:
        mkeys = list(pdoc.metadata.keys())
        pdoc.excluded_embed_metadata_keys = mkeys
        pdoc.excluded_llm_metadata_keys = mkeys

    splitter = SentenceSplitter(chunk_size=260, chunk_overlap=45)
    raw_text_nodes = splitter.get_nodes_from_documents(page_docs)

    text_nodes: list[TextNode] = []
    per_page_counter: dict[int, int] = {}
    for raw_node in raw_text_nodes:
        content = raw_node.get_content().strip()
        if not content:
            continue
        raw_src = raw_node.metadata.get("source", 1)
        try:
            page_num = int(raw_src)
        except (TypeError, ValueError):
            page_num = 1
        idx = per_page_counter.get(page_num, 0)
        per_page_counter[page_num] = idx + 1
        meta = {
            "document_id": document_id,
            "kind": "texte",
            "page": page_num,
            "source": filename,
            "filename": filename,
            "version": doc_version,
            "access_level": access_lvl,
        }
        text_nodes.append(
            _make_text_node(f"{document_id}:texte:{page_num}:{idx}", content, meta)
        )

    # 2. Extraction structurée des tableaux (page.find_tables()) et des figures (PyMuPDF)
    _notify(progress_cb, "Extraction des tableaux et des figures...", 0.25)
    doc_img_dir = config.IMAGES_DIR / document_id[:16]
    doc_img_dir.mkdir(parents=True, exist_ok=True)
    for old_png in doc_img_dir.glob("page_*.png"):
        old_png.unlink()

    table_nodes: list[TextNode] = []
    table_pages: list[int] = []
    extracted_images: list[dict[str, Any]] = []

    with pymupdf.open(pdf_path) as pdf_doc:
        for page_num, page in enumerate(pdf_doc, start=1):
            # Tableaux structurés
            table_caption = _extract_captions(page, "Table")
            found_tables = page.find_tables()
            for t_idx, table in enumerate(found_tables.tables):
                md_table = _table_to_markdown(table)
                if not md_table:
                    continue
                full_table_text = (
                    f"{table_caption}\n\n{md_table}".strip() if table_caption else md_table
                )
                t_meta = {
                    "document_id": document_id,
                    "kind": "tableau",
                    "page": page_num,
                    "source": filename,
                    "filename": filename,
                    "version": doc_version,
                    "access_level": access_lvl,
                }
                table_nodes.append(
                    _make_text_node(
                        f"{document_id}:tableau:{page_num}:{t_idx}",
                        full_table_text,
                        t_meta,
                    )
                )
                table_pages.append(page_num)

            # Images avec masque alpha et légendes "Figure N:"
            fig_caption = _extract_captions(page, "Figure")
            page_images = list(page.get_images(full=True))
            page_images.sort(
                key=lambda info: (
                    page.get_image_rects(info[0])[0].x0
                    if page.get_image_rects(info[0])
                    else 0.0
                )
            )
            for rank, info in enumerate(page_images):
                xref, smask = info[0], info[1]
                img_filename = f"page_{page_num:03d}_image_{xref}.png"
                img_abs_path = doc_img_dir / img_filename
                _extract_image_rgb(pdf_doc, xref, smask).save(img_abs_path)

                position = ""
                if len(page_images) == 2:
                    side = ("left", "right")[rank]
                    position = f" [This image is the {side} part of the figure.]"
                caption_text = (fig_caption + position).strip()
                rel_path = str(img_abs_path.relative_to(config.PROJECT_ROOT))
                image_id = f"{document_id}:image:{img_filename}"
                extracted_images.append(
                    {
                        "image_id": image_id,
                        "img_filename": img_filename,
                        "page": page_num,
                        "abs_path": img_abs_path,
                        "rel_path": rel_path,
                        "legende": caption_text,
                    }
                )

    # 3. Descriptions VLM (qwen2.5vl:3b) + embeddings CLIP (512 dim) des images
    desc_nodes: list[TextNode] = []
    image_rows: list[dict[str, Any]] = []
    total_imgs = max(1, len(extracted_images))
    for idx, img_info in enumerate(extracted_images, start=1):
        _notify(
            progress_cb,
            f"Analyse VLM et encodage CLIP de la figure {idx}/{len(extracted_images)}...",
            0.35 + 0.30 * (idx / total_imgs),
        )
        vlm_desc = vision.describe_image(img_info["abs_path"])
        clip_vec = embeddings.embed_image(img_info["abs_path"])
        image_rows.append(
            {
                **img_info,
                "description": vlm_desc,
                "embedding": clip_vec,
            }
        )

        combined_desc = "\n".join(
            part
            for part in (
                f"Figure caption: {img_info['legende']}" if img_info["legende"] else "",
                f"Visible labels in figure (VLM): {vlm_desc}" if vlm_desc else "",
            )
            if part
        ).strip()
        d_meta = {
            "document_id": document_id,
            "kind": "description_image",
            "page": img_info["page"],
            "image_id": img_info["image_id"],
            "chemin": img_info["rel_path"],
            "source": filename,
            "filename": filename,
            "version": doc_version,
            "access_level": access_lvl,
        }
        desc_nodes.append(
            _make_text_node(
                f"{document_id}:description_image:{img_info['img_filename']}",
                combined_desc or f"Figure on page {img_info['page']}",
                d_meta,
            )
        )

    # 4. Embeddings mxbai-embed-large (1024 dim normalisés) sur tous les nœuds LlamaIndex
    all_nodes: list[TextNode] = [*text_nodes, *table_nodes, *desc_nodes]
    _notify(
        progress_cb,
        f"Calcul des embeddings mxbai-embed-large ({len(all_nodes)} nœuds)...",
        0.75,
    )
    if all_nodes:
        node_texts = [n.get_content() for n in all_nodes]
        node_vecs = embeddings.embed_texts(node_texts)
        for node, vec in zip(all_nodes, node_vecs):
            node.embedding = vec

    # 5. Écriture transactionnelle idempotente (purge stricte par document_id SHA-256)
    _notify(progress_cb, "Enregistrement transactionnel dans PostgreSQL / PGVector...", 0.90)
    with db.get_connection(dsn) as conn:
        with conn.transaction():
            db.purge_document(conn, document_id)
            conn.execute(
                """
                INSERT INTO documents (document_id, filename, n_pages, version, access_level)
                VALUES (%s, %s, %s, %s, %s);
                """,
                (document_id, filename, n_pages, doc_version, access_lvl),
            )
            for row in image_rows:
                conn.execute(
                    """
                    INSERT INTO images_clip (
                      image_id, document_id, page, chemin, legende, description,
                      version, access_level, source, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        row["image_id"],
                        document_id,
                        row["page"],
                        row["rel_path"],
                        row["legende"],
                        row["description"],
                        doc_version,
                        access_lvl,
                        filename,
                        row["embedding"],
                    ),
                )

    store = db.get_pg_vector_store(perform_setup=False, dsn=dsn)
    try:
        if all_nodes:
            store.add(all_nodes)
    except Exception:
        with db.get_connection(dsn) as conn:
            with conn.transaction():
                db.purge_document(conn, document_id)
        raise

    _notify(progress_cb, "Indexation terminée.", 1.0)
    return {
        "document_id": document_id,
        "filename": filename,
        "version": doc_version,
        "access_level": access_lvl,
        "n_pages": n_pages,
        "n_texte": len(text_nodes),
        "n_tableau": len(table_nodes),
        "table_pages": sorted(set(table_pages)),
        "n_images": len(image_rows),
        "n_descriptions": len(desc_nodes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingère un fichier PDF dans PostgreSQL / PGVector pour MaintiDoc."
    )
    parser.add_argument("pdf_path", help="Chemin du fichier PDF à indexer")
    parser.add_argument(
        "--version",
        default=config.DEFAULT_DOC_VERSION,
        help="Version du document (défaut : v1)",
    )
    parser.add_argument(
        "--access-level",
        default=config.DEFAULT_DOC_ACCESS_LEVEL,
        choices=config.ACCESS_LEVELS,
        help="Niveau d'accès du document (défaut : public)",
    )
    args = parser.parse_args(argv)

    summary = ingest_pdf(
        args.pdf_path,
        version=args.version,
        access_level=args.access_level,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
