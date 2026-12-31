"""Description textuelle des figures par VLM local (qwen2.5vl:3b via Ollama) avec cache."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from PIL import Image

from maintidoc import config

VLM_PROMPT: str = (
    "List the text labels you can read in this figure, each once. "
    "Do not describe connections. Do not guess."
)

PHOTO_PREFIX: str = "Photo description (VLM): "
PHOTO_PROMPT: str = (
    "Describe in two short sentences only what is clearly visible in this picture: objects, colors, "
    "people, positions. Do not mention or transcribe any text, number or brand. Do not guess."
)  # sur une petite photo, le modèle invente les inscriptions (« 1000 PSI », « 2000000 »)
# En dessous de ce nombre de mots lus, l'image est traitée comme une photo et non comme un schéma
MIN_LABEL_WORDS: int = 6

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
            num_ctx=4096,  # par défaut Ollama réserve 32 768 jetons, ce qui sature 16 Go de RAM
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


def _image_message(image_path: Path, prompt: str) -> HumanMessage:
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    rgb.save(buffer, "PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": data_url},
        ]
    )


def ask_vlm_json(image_path: Path, prompt: str, cache_key: str, schema: dict) -> str:
    """Interroge le VLM avec un schéma JSON imposé. Cache en mémoire : photo d'un utilisateur."""
    if cache_key not in _mem_cache:
        model = _get_vlm().bind(format=schema)
        _mem_cache[cache_key] = str(model.invoke([_image_message(image_path, prompt)]).content)
    return _mem_cache[cache_key]


def _ask_vlm(image_path: Path, prompt: str, cache_key: str) -> str:
    """Interroge le VLM sur une image, avec cache mémoire et disque."""
    if cache_key in _mem_cache:
        return _mem_cache[cache_key]
    disk_cache = _load_disk_cache()
    if cache_key in disk_cache:
        _mem_cache[cache_key] = disk_cache[cache_key]
        return disk_cache[cache_key]

    answer = str(_get_vlm().invoke([_image_message(image_path, prompt)]).content).strip()
    _mem_cache[cache_key] = answer
    disk_cache[cache_key] = answer
    _save_disk_cache(disk_cache)
    return answer


def _drop_transcriptions(description: str) -> str:
    """Retire les phrases où le modèle cite un chiffre ou un texte : il se trompe trop souvent."""
    sentences = re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"”])\s+", description)
    return " ".join(s for s in sentences if not re.search(r"\d|[\"“”«]", s))


def describe_image(image_path: str | Path) -> str:
    """Étiquettes lisibles d'un schéma, ou description courte d'une photo sans texte."""
    path = Path(image_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    labels = _ask_vlm(path, VLM_PROMPT, digest)
    if len(labels.split()) >= MIN_LABEL_WORDS:
        return labels
    prompt_key = hashlib.sha256(PHOTO_PROMPT.encode()).hexdigest()[:8]
    return PHOTO_PREFIX + _drop_transcriptions(
        _ask_vlm(path, PHOTO_PROMPT, f"{digest}:{prompt_key}")
    )


def release_vlm() -> None:
    """Décharge le VLM (environ 10 Go) pour laisser la mémoire aux autres modèles."""
    if _vlm is None:
        return
    body = json.dumps({"model": config.VLM_MODEL, "keep_alive": 0}).encode()
    request = urllib.request.Request(f"{config.OLLAMA_BASE_URL}/api/generate", data=body)
    try:
        urllib.request.urlopen(request, timeout=10).close()
    except OSError:
        pass  # simple optimisation : l'ingestion peut continuer
