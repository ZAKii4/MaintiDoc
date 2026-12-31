"""Pipeline d'ingestion PDF -> LlamaIndex + PyMuPDF (tableaux/images) + VLM -> PostgreSQL / PGVector."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pymupdf
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.readers.file import PyMuPDFReader
from PIL import Image

from maintidoc import config, db, embeddings, vision

ProgressCallback = Callable[[str, float], None]

MIN_IMAGE_SIDE = 150  # pixels ; en dessous, icône ou élément décoratif
CAPTION_OVERLAP = 12.0  # points ; tolérance quand le cadre déborde sur sa légende
CAPTION_ABOVE_PENALTY = 40.0  # points ; une légende au-dessus n'est retenue qu'à défaut
PROSE_LINE_LENGTH = 60  # caractères
FIGURE_CAPTION_GAP = 20.0  # points entre le bas d'une figure et sa légende
MIN_FRAME_SIDE = 72.0  # points, soit 150 pixels au rendu ci-dessous
FIGURE_DPI = 150


@dataclass
class Caption:
    text: str
    rect: pymupdf.Rect


@dataclass
class Figure:
    filename: str
    rect: pymupdf.Rect
    caption: Caption | None
    image: Image.Image
    labels: str = ""  # texte exact du PDF, pour un dessin vectoriel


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


def _extract_captions(page: pymupdf.Page, prefix: str) -> list[Caption]:
    """Légendes « Figure 1: … » ou « Figure 1-2. … » d'une page, avec leur position."""
    start = re.compile(rf"^{re.escape(prefix)}\s+\d+(?:-\d+)?\s*[:.]\s*\S")
    captions: list[Caption] = []
    for block in page.get_text("dict")["blocks"]:
        current: Caption | None = None
        for line in block.get("lines", []):
            text = " ".join("".join(span["text"] for span in line["spans"]).split())
            if start.match(text):
                current = Caption(text, pymupdf.Rect(line["bbox"]))
                captions.append(current)
            elif current is not None and text:
                current.text = f"{current.text} {text}"
                current.rect |= pymupdf.Rect(line["bbox"])
    return captions


def _nearest_caption(rect: pymupdf.Rect, captions: list[Caption]) -> Caption | None:
    """Légende la plus proche, en préférant celle qui est placée sous l'élément."""

    def distance(caption: Caption) -> float:
        box = caption.rect
        dx = max(box.x0 - rect.x1, rect.x0 - box.x1, 0.0)
        below = box.y0 >= rect.y1 - CAPTION_OVERLAP
        dy = max(box.y0 - rect.y1, 0.0) if below else max(rect.y0 - box.y1, 0.0) + CAPTION_ABOVE_PENALTY
        return dx + dy

    return min(captions, key=distance, default=None)


def _select_images(pdf_doc: pymupdf.Document) -> dict[int, list[tuple[Any, ...]]]:
    """Images utiles par page (à partir de 1) : ni trop petites, ni décoratives, ni invisibles.

    Une image est décorative si le même contenu (SHA-256) apparaît sur plusieurs pages.
    """
    pages_by_digest: dict[str, set[int]] = {}
    digest_by_xref: dict[int, str] = {}
    candidates: dict[int, list[tuple[Any, ...]]] = {}
    for page_num, page in enumerate(pdf_doc, start=1):
        for info in page.get_images(full=True):
            xref, smask, width, height = info[:4]
            if min(width, height) < MIN_IMAGE_SIDE or not page.get_image_rects(xref):
                continue
            if xref not in digest_by_xref:
                pixels = _extract_image_rgb(pdf_doc, xref, smask)
                digest_by_xref[xref] = hashlib.sha256(
                    f"{pixels.size}".encode() + pixels.tobytes()
                ).hexdigest()
            pages_by_digest.setdefault(digest_by_xref[xref], set()).add(page_num)
            candidates.setdefault(page_num, []).append(info)
    return {
        page_num: [info for info in infos if len(pages_by_digest[digest_by_xref[info[0]]]) == 1]
        for page_num, infos in candidates.items()
    }


def _figure_frame(caption: Caption, frames: list[pymupdf.Rect]) -> pymupdf.Rect | None:
    """Cadre vectoriel posé juste au-dessus d'une légende, s'il existe."""
    for frame in frames:
        gap = caption.rect.y0 - frame.y1
        overlaps = min(frame.x1, caption.rect.x1) > max(frame.x0, caption.rect.x0)
        if -CAPTION_OVERLAP <= gap <= FIGURE_CAPTION_GAP and overlaps:
            return frame
    return None


def _page_figures(
    pdf_doc: pymupdf.Document,
    page: pymupdf.Page,
    images: list[tuple[Any, ...]],
    captions: list[Caption],
    table_captions: list[Caption],
) -> list[Figure]:
    """Figures d'une page : photos telles quelles, dessins vectoriels par rendu de leur cadre.

    Dans un dessin vectoriel, l'image intégrée n'est souvent qu'une ombre portée (transparente) :
    l'extraire seule donnerait une silhouette noire. On rend alors le cadre complet de la figure.
    """
    frames = [
        frame
        for frame in (page.cluster_drawings() if captions else [])
        if min(frame.width, frame.height) >= MIN_FRAME_SIDE
    ]
    figures: list[Figure] = []
    illustrated: list[Caption] = []
    for info in images:
        xref, smask = info[0], info[1]
        rect = page.get_image_rects(xref)[0]
        caption = _nearest_caption(rect, captions)
        if smask and caption and _figure_frame(caption, frames):
            continue  # ombre d'un dessin vectoriel, rendu plus bas
        name = f"page_{page.number + 1:03d}_image_{xref}.png"
        figures.append(Figure(name, rect, caption, _extract_image_rgb(pdf_doc, xref, smask)))
        if caption:
            illustrated.append(caption)

    for number, caption in enumerate(captions, start=1):
        if any(caption is other for other in [*illustrated, *table_captions]):
            continue
        frame = _figure_frame(caption, frames)
        if frame is None:
            continue
        pixmap = page.get_pixmap(clip=frame, dpi=FIGURE_DPI)
        image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
        name = f"page_{page.number + 1:03d}_figure_{number}.png"
        labels = " ".join(page.get_text(clip=frame).split())
        figures.append(Figure(name, frame, caption, image, labels))
    return sorted(figures, key=lambda figure: figure.rect.x0)


def _column_edges(page: pymupdf.Page, area: pymupdf.Rect) -> list[float]:
    """Abscisses des filets verticaux tracés dans une zone, bords compris."""
    heights: dict[int, float] = {}
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l" and abs(item[1].x - item[2].x) < 1:
                x, top, bottom = item[1].x, *sorted((item[1].y, item[2].y))
            elif item[0] == "re" and item[1].width < 2:
                x, top, bottom = item[1].x0, item[1].y0, item[1].y1
            else:
                continue
            visible = min(bottom, area.y1) - max(top, area.y0)
            if visible > 0:
                heights[round(x)] = heights.get(round(x), 0.0) + visible
    inner = [x for x, height in heights.items() if height > area.height / 2]
    return sorted({round(area.x0), *(x for x in inner if area.x0 < x < area.x1), round(area.x1)})


def _cells_from_edges(
    page: pymupdf.Page, boxes: list[pymupdf.Rect], edges: list[float]
) -> list[list[str | None]]:
    """Range les mots de chaque ligne dans les colonnes délimitées par les filets."""
    words = page.get_text("words")
    rows: list[list[str | None]] = []
    for box in boxes:
        cells: list[list[str]] = [[] for _ in edges[1:]]
        for x0, y0, x1, y1, word, *_ in words:
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if box.y0 <= y < box.y1 and edges[0] <= x < edges[-1]:
                cells[sum(x >= edge for edge in edges[1:])].append(word)
        rows.append([" ".join(cell) for cell in cells])
    return rows


def _split_table_rows(
    page: pymupdf.Page, table: Any, captions: list[Caption]
) -> list[tuple[list[list[str | None]], pymupdf.Rect]]:
    """Sépare les tableaux fusionnés à tort : une légende située à l'intérieur marque une coupure."""
    rows = list(zip(table.extract() or [], (pymupdf.Rect(row.bbox) for row in table.rows)))
    cuts = sorted(
        c.rect.y0 for c in captions if table.bbox[1] < c.rect.y0 and c.rect.y1 < table.bbox[3]
    )
    parts: list[tuple[list[list[str | None]], pymupdf.Rect]] = []
    top = float("-inf")
    for bottom in [*cuts, float("inf")]:
        group = [(cells, box) for cells, box in rows if top <= box.y0 < bottom]
        if group:
            area = pymupdf.Rect(group[0][1])
            for _, box in group[1:]:
                area |= box
            if bottom != float("inf"):
                area.y1 = min(area.y1, bottom)
            cells = [row for row, _ in group]
            if cuts:  # la fusion a aussi brouillé les colonnes : on repart des filets tracés
                boxes = [box & area for _, box in group]
                cells = _cells_from_edges(page, boxes, _column_edges(page, area))
            parts.append((cells, area))
        top = bottom
    return parts


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convertit les lignes d'un tableau en Markdown en déroulant les sous-lignes fusionnées."""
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
        if any(len(line) > PROSE_LINE_LENGTH for sc in split_cells for line in sc):
            # Cellule de prose sur plusieurs lignes : ce n'est pas une pile de sous-lignes
            expanded.append([" ".join(" ".join(sc).split()) for sc in split_cells])
        elif n_sub > 1 and all(len(sc) <= n_sub for sc in split_cells[1:]):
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

    table_nodes: list[TextNode] = []
    table_pages: list[int] = []
    extracted_images: list[dict[str, Any]] = []

    with pymupdf.open(pdf_path) as pdf_doc:
        selected_images = _select_images(pdf_doc)
        for page_num, page in enumerate(pdf_doc, start=1):
            # Tableaux structurés : légende « Table N », ou « Figure N » si la page n'en a pas
            fig_captions = _extract_captions(page, "Figure")
            table_captions = _extract_captions(page, "Table") or fig_captions
            page_tables = [
                part
                for table in page.find_tables().tables
                for part in _split_table_rows(page, table, table_captions)
            ]
            used_by_tables: list[Caption] = []
            for t_idx, (rows, area) in enumerate(page_tables):
                md_table = _table_to_markdown(rows)
                if not md_table:
                    continue
                table_caption = _nearest_caption(area, table_captions)
                if table_caption:
                    used_by_tables.append(table_caption)
                full_table_text = (
                    f"{table_caption.text}\n\n{md_table}" if table_caption else md_table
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

            # Figures : photos et dessins vectoriels, chacun rattaché à la légende la plus proche
            page_figures = _page_figures(
                pdf_doc, page, selected_images.get(page_num, []), fig_captions, used_by_tables
            )
            for rank, figure in enumerate(page_figures):
                img_filename = figure.filename
                img_abs_path = doc_img_dir / img_filename
                figure.image.save(img_abs_path)

                caption_text = figure.caption.text if figure.caption else ""
                same_figure = [k for k, o in enumerate(page_figures) if o.caption is figure.caption]
                if figure.caption and len(same_figure) == 2:
                    side = ("left", "right")[same_figure.index(rank)]
                    caption_text += f" [This image is the {side} part of the figure.]"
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
                        "labels": figure.labels,
                    }
                )

    # 3. Descriptions VLM (qwen2.5vl:3b) + embeddings CLIP (512 dim) des images
    desc_nodes: list[TextNode] = []
    image_rows: list[dict[str, Any]] = []
    total_imgs = max(1, len(extracted_images))
    for idx, img_info in enumerate(extracted_images, start=1):
        _notify(
            progress_cb,
            f"Description de la figure {idx}/{len(extracted_images)}...",
            0.35 + 0.30 * (idx / total_imgs),
        )
        labels = img_info["labels"]
        if len(labels.split()) >= vision.MIN_LABEL_WORDS:
            description, described_as = labels, "Labels in figure: "  # exact, VLM inutile
        else:
            description = vision.describe_image(img_info["abs_path"])
            is_photo = description.startswith(vision.PHOTO_PREFIX)
            if is_photo and labels:
                description += f"\nLabels in figure: {labels}"
            described_as = "" if is_photo else "Visible labels in figure (VLM): "
        image_rows.append({**img_info, "description": description})

        combined_desc = "\n".join(
            part
            for part in (
                f"Figure caption: {img_info['legende']}" if img_info["legende"] else "",
                described_as + description if description else "",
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

    vision.release_vlm()
    for row in image_rows:
        row["embedding"] = embeddings.embed_image(row["abs_path"])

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

    # 5. Purge (par document_id SHA-256) et insertion dans une seule transaction
    _notify(progress_cb, "Enregistrement transactionnel dans PostgreSQL / PGVector...", 0.90)
    with db.document_transaction(dsn) as (conn, store):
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
        if all_nodes:
            store.add(all_nodes)

    # Les anciennes images ne sont supprimées qu'une fois la nouvelle version validée
    kept_images = {row["img_filename"] for row in image_rows}
    for old_png in doc_img_dir.glob("page_*.png"):
        if old_png.name not in kept_images:
            old_png.unlink()
    if not any(doc_img_dir.iterdir()):
        doc_img_dir.rmdir()  # document sans figure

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
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=str(config.DEFAULT_PDF_PATH),
        help="Chemin du fichier PDF à indexer (défaut : le manuel de la FAA)",
    )
    parser.add_argument(
        "--version",
        default=config.DEFAULT_DOC_VERSION,
        help="Version du document (défaut : v1)",
    )
    parser.add_argument(
        "--access-level",
        choices=config.ACCESS_LEVELS,
        help="Niveau d'accès du document (défaut : technicien pour le manuel, public sinon)",
    )
    args = parser.parse_args(argv)

    summary = ingest_pdf(
        args.pdf_path,
        version=args.version,
        access_level=args.access_level or config.default_access_level(args.pdf_path),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
