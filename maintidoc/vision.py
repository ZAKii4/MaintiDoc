"""Description textuelle des figures par VLM local (qwen2.5vl:3b via Ollama) avec cache."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from PIL import Image

from maintidoc import config

VLM_PROMPT: str = (
    "List the text labels you can read in this figure, each once. "
    "Do not describe connections. Do not guess."
)

_vlm: ChatOllama | None = None
_mem_cache: dict[str, str] = {}


def _get_vlm() -> ChatOllama:
    global _vlm
    if _vlm is None:
        _vlm = ChatOllama(
            model=config.VLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=0,
            num_predict=300,
            repeat_penalty=1.15,
        )
    return _vlm


def _cache_file() -> Path:
    config.ensure_Runtime_dirs()
    return config.CACHE_DIR / "vlm_descriptions.json"


def _load_disk_cache() -> dict[str, str]:
    path = _cache_file()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_disk_cache(cache: dict[str, str]) -> None:
    path = _cache_file()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def describe_image(image_path: str | Path) -> str:
    """Retourne la liste des étiquettes lisibles d'une image (cache mémoire + disque par SHA-256)."""
    p = Path(image_path)
    img_hash = hashlib.sha256(p.read_bytes()).hexdigest()

    if img_hash in _mem_cache:
        return _mem_cache[img_hash]

    disk_cache = _load_disk_cache()
    if img_hash in disk_cache:
        _mem_cache[img_hash] = disk_cache[img_hash]
        return disk_cache[img_hash]

    with Image.open(p) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    rgb.save(buffer, "PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    response = _get_vlm().invoke(
        [
            HumanMessage(
                content=[
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url", "image_url": data_url},
                ]
            )
        ]
    )
    description = str(response.content).strip()
    _mem_cache[img_hash] = description
    disk_cache[img_hash] = description
    _save_disk_cache(disk_cache)
    return description
