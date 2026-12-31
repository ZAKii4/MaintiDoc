"""Extraction du manuel de la FAA : filtre d'images, figures vectorielles et tableaux (sans LLM)."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pymupdf
from PIL import Image

from maintidoc import config, ingestion, vision


def _png(color: str, size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_small_and_repeated_images_are_ignored() -> None:
    logo, icon = _png("navy", (200, 200)), _png("red", (149, 400))
    useful = {1: _png("orange", (200, 150)), 2: _png("green", (300, 300))}
    with pymupdf.open() as doc:
        for number in (1, 2):
            page = doc.new_page()
            page.insert_image(pymupdf.Rect(20, 20, 80, 80), stream=logo)  # répété : décoratif
            page.insert_image(pymupdf.Rect(100, 20, 130, 100), stream=icon)  # 149 px : trop petit
            page.insert_image(pymupdf.Rect(50, 200, 300, 400), stream=useful[number])
        selected = ingestion._select_images(doc)
    sizes = {page: [info[2:4] for info in infos] for page, infos in selected.items()}
    assert sizes == {1: [(200, 150)], 2: [(300, 300)]}


def test_manual_is_the_default_document_for_technicians(tmp_path: Path) -> None:
    assert config.DEFAULT_PDF_PATH == config.MANUAL_PDF_PATH
    assert config.DEFAULT_PDF_PATH.is_file()
    assert config.default_access_level(config.MANUAL_PDF_PATH) == "technicien"
    assert config.default_access_level(config.ARTICLE_PDF_PATH) == "public"
    # Une copie téléversée du manuel ne doit pas devenir publique
    copy = shutil.copy2(config.MANUAL_PDF_PATH, tmp_path / "copie.pdf")
    assert config.default_access_level(copy) == "technicien"


def _figures(doc: pymupdf.Document, page_number: int) -> list[ingestion.Figure]:
    page = doc[page_number - 1]
    images = ingestion._select_images(doc).get(page_number, [])
    return ingestion._page_figures(doc, page, images, ingestion._extract_captions(page, "Figure"), [])


def test_each_figure_gets_its_own_caption() -> None:
    with pymupdf.open(config.MANUAL_PDF_PATH) as doc:
        bottle, diamond = _figures(doc, 3)
        points = next(f for f in _figures(doc, 10) if "1-11" in f.caption.text)
    assert bottle.caption.text == "Figure 1-1. A typical nitrogen bottle."
    assert diamond.caption.text == "Figure 1-2. A risk diamond."
    # Le losange est un dessin vectoriel : le rendu est en couleur, pas une silhouette noire
    colors = diamond.image.convert("RGB").getcolors(maxcolors=1_000_000)
    assert any(red > 180 and green < 90 and blue < 90 for _, (red, green, blue) in colors)
    assert "Nose landing gear tiedown loop" in points.labels


def test_merged_tables_are_split_at_the_caption() -> None:
    with pymupdf.open(config.MANUAL_PDF_PATH) as doc:
        page = doc[6]
        captions = ingestion._extract_captions(page, "Figure")
        parts = [
            part
            for table in page.find_tables().tables
            for part in ingestion._split_table_rows(page, table, captions)
        ]
        found = [
            (ingestion._nearest_caption(area, captions).text, ingestion._table_to_markdown(rows))
            for rows, area in parts
        ]
    assert [caption.split(".")[0] for caption, _ in found] == ["Figure 1-5", "Figure 1-6"]
    assert "Halon 1301" in found[0][1] and "Least toxic" not in found[0][1]
    assert "Least toxic" in found[1][1] and "Loaded stream" not in found[1][1]
    # Colonnes : matériau, classes A, B, C, D, puis les 6 modes d'expulsion
    rows = {
        cells[0]: cells[1:]
        for cells in ([c.strip() for c in line.strip("|").split("|")] for line in found[0][1].splitlines())
    }
    assert rows["Carbon dioxide"][:4] == ["", "X+", "X", ""]
    assert rows["Dry powder (metal fires)"][:4] == ["", "", "", "X"]
    assert "| 5a | Gases or vapors much less toxic than Group 4" in found[1][1]


def test_numbers_and_texts_read_by_the_vlm_are_dropped() -> None:
    raw = "A diamond with four colors. The number 3 is in the blue section. It reads \"USAF.\" It is flat."
    assert vision._drop_transcriptions(raw) == "A diamond with four colors. It is flat."
