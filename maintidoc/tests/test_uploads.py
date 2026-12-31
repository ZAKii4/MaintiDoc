from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from maintidoc import config, uploads


def _png(size: tuple[int, int] = (20, 20), kind: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, kind)
    return buffer.getvalue()


def test_only_valid_images_are_stored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path)
    saved = uploads.save_query_image(_png())
    assert saved.parent == tmp_path and saved.suffix == ".png" and saved.name.startswith("requete_")
    monkeypatch.setattr(uploads, "MAX_PIXELS", 1000)
    for bad in (b"pas une image", _png()[:40], _png(kind="GIF"), _png((100, 100)), b"0" * (uploads.MAX_IMAGE_BYTES + 1)):
        with pytest.raises(uploads.InvalidImage):
            uploads.save_query_image(bad)
    assert list(tmp_path.iterdir()) == [saved]
