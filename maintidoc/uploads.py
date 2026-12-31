"""Enregistrement des images envoyées par les utilisateurs (interface, API, bot)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image

from maintidoc import config

IMAGE_SUFFIXES = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000  # une petite image compressée peut se déplier en plusieurs gigaoctets


class InvalidImage(ValueError):
    """Fichier trop gros, illisible ou d'un format non accepté."""


def save_query_image(data: bytes) -> Path:
    """Vérifie et enregistre l'image. Le nom vient du contenu, jamais de l'utilisateur."""
    if len(data) > MAX_IMAGE_BYTES:
        raise InvalidImage("Image trop volumineuse (10 Mo au plus).")
    try:
        with Image.open(io.BytesIO(data)) as image:
            suffix = IMAGE_SUFFIXES[image.format or ""]
            too_big = image.width * image.height > MAX_PIXELS
            image.verify()
    except Exception as exc:  # Pillow lève des types variés selon le défaut
        raise InvalidImage("Image illisible : envoie un fichier PNG, JPEG ou WebP valide.") from exc
    if too_big:
        raise InvalidImage("Image trop grande (40 millions de pixels au plus).")
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = config.UPLOADS_DIR / f"requete_{hashlib.sha256(data).hexdigest()[:16]}{suffix}"
    target.write_bytes(data)
    return target
