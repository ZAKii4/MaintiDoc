"""Reranker multilingue : relit chaque passage avec la question, et lui donne un score de 0 à 1."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from maintidoc import config

MAX_TOKENS = 384
# Sur MPS, chaque nouvelle longueur garde de la mémoire : on arrondit pour n'en avoir que 6
PAD_STEP = 64
logger = logging.getLogger(__name__)


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=2)
def load(folder: Path) -> tuple[Any, Any]:
    """Charge un reranker local. Aucun téléchargement n'est fait pendant une question."""
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
    return tokenizer, model.to(device()).eval()


@lru_cache(maxsize=4)
def _find(choice: str) -> Path | None:
    """Cherche le modèle demandé, puis le modèle public. Le résultat est gardé : un seul avertissement."""
    if choice not in config.RERANKER_DIRS:
        return None
    for name in dict.fromkeys((choice, "initial")):
        if (config.RERANKER_DIRS[name] / "config.json").is_file():
            if name != choice:
                logger.warning("Reranker « %s » absent : « %s » est utilisé.", choice, name)
            return config.RERANKER_DIRS[name]
    logger.warning("Aucun reranker installé : lance « python -m maintidoc.reranker ».")
    return None


def active_folder() -> Path | None:
    """Dossier du reranker à utiliser, ou None s'il est désactivé ou absent."""
    return _find(config.RERANKER)


@torch.inference_mode()
def score(query: str, passages: list[str], folder: Path) -> list[float]:
    if not passages:
        return []
    tokenizer, model = load(folder)
    batch = tokenizer(
        [query] * len(passages), passages, padding=True, truncation="only_second",
        max_length=MAX_TOKENS, pad_to_multiple_of=PAD_STEP, return_tensors="pt",
    ).to(model.device)  # fmt: skip
    return torch.sigmoid(model(**batch).logits.squeeze(-1).float()).cpu().tolist()


def rerank(queries: list[str], items: list[dict[str, Any]], k: int, folder: Path | None = None) -> list[dict[str, Any]]:
    """Reclasse les passages selon leur meilleur score parmi les versions de la question.

    Sans reranker disponible, l'ordre reçu est gardé. Le score de similarité n'est pas modifié ;
    celui du reranker est ajouté dans « rerank ».
    """
    folder = folder or active_folder()
    if folder is None or not items:
        return items[:k]
    texts = [str(item.get("content") or "") for item in items]
    columns = zip(*(score(query, texts, folder) for query in dict.fromkeys(queries)))
    scored = [{**item, "rerank": max(column)} for item, column in zip(items, columns)]
    return sorted(scored, key=lambda item: item["rerank"], reverse=True)[:k]


def download() -> Path:
    """Télécharge le reranker public (environ 490 Mo) dans models/, dans la version testée."""
    from huggingface_hub import snapshot_download

    files = ["config.json", "model.safetensors", "tokenizer*.json", "special_tokens_map.json"]
    snapshot_download(
        config.RERANKER_SOURCE, revision=config.RERANKER_REVISION, allow_patterns=files,
        local_dir=config.RERANKER_DIRS["initial"],
    )  # fmt: skip
    return config.RERANKER_DIRS["initial"]


if __name__ == "__main__":
    print("Reranker installé :", download().name)
