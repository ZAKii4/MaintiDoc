"""Embeddings open source normalisés : texte (1024 dim, via Ollama) et CLIP ViT-B-32 (512 dim)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import open_clip
import torch
from llama_index.embeddings.ollama import OllamaEmbedding
from PIL import Image

from maintidoc import config


def l2_normalize(vec: list[float]) -> list[float]:
    """Normalise un vecteur flottant en norme L2 = 1.0."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        raise ValueError("Vecteur d'embedding de norme nulle.")
    return [x / norm for x in vec]


class NormalizedOllamaEmbedding(OllamaEmbedding):
    """Wrapper LlamaIndex OllamaEmbedding garantissant norme L2 = 1 ± 1e-6 et repli si >512 tokens."""

    def _embed_single_safe(self, text: str) -> list[float]:
        candidate = text
        for limit in (None, 1400, 1000, 750, 500):
            if limit is not None:
                candidate = text[:limit]
            try:
                res = self._client.embed(
                    model=self.model_name,
                    input=candidate,
                    truncate=True,
                    options=self.ollama_additional_kwargs,
                    keep_alive=self.keep_alive,
                )
                return l2_normalize(list(res.embeddings[0]))
            except Exception as exc:
                if "exceeds the context length" not in str(exc) or limit == 500:
                    raise
        raise RuntimeError("Impossible d'encoder le texte dans la fenêtre de contexte.")

    def get_general_text_embedding(self, texts: str) -> list[float]:
        return self._embed_single_safe(texts)

    def get_general_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        try:
            result = self._client.embed(
                model=self.model_name,
                input=texts,
                truncate=True,
                options=self.ollama_additional_kwargs,
                keep_alive=self.keep_alive,
            )
            return [l2_normalize(list(v)) for v in result.embeddings]
        except Exception as exc:
            if "exceeds the context length" not in str(exc):
                raise
            return [self._embed_single_safe(t) for t in texts]

    async def aget_general_text_embedding(self, text: str) -> list[float]:
        return self._embed_single_safe(text)

    async def aget_general_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self.get_general_text_embeddings(texts)


_text_embed_model: NormalizedOllamaEmbedding | None = None
_clip_bundle: tuple[Any, Any, Any] | None = None


def get_text_embed_model(batch_size: int = 16) -> NormalizedOllamaEmbedding:
    """Retourne le modèle de texte configuré (1024 dim, normalisé), avec sa consigne de requête."""
    global _text_embed_model
    if _text_embed_model is None:
        _text_embed_model = NormalizedOllamaEmbedding(
            model_name=config.TEXT_EMBED_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            embed_batch_size=batch_size,
            query_instruction=config.QUERY_INSTRUCTIONS.get(config.TEXT_EMBED_MODEL.split(":")[0]),
        )
    return _text_embed_model


def embed_texts(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Encode une liste de textes par lots (vecteurs 1024 dim normalisés)."""
    if not texts:
        return []
    model = get_text_embed_model(batch_size=batch_size)
    results: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        results.extend(model.get_text_embedding_batch(chunk))
    return results


def embed_text_query(query: str) -> list[float]:
    """Encode une requête textuelle avec la consigne du modèle (vecteur 1024 dim normalisé)."""
    return get_text_embed_model().get_query_embedding(query)


def _get_clip() -> tuple[Any, Any, Any]:
    """Charge paresseusement OpenCLIP ViT-B-32 (laion2b_s34b_b79k) sur CPU."""
    global _clip_bundle
    if _clip_bundle is None:
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL_NAME,
            pretrained=config.CLIP_PRETRAINED,
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL_NAME)
        _clip_bundle = (model, preprocess, tokenizer)
    return _clip_bundle


def en_carre(image: Image.Image) -> Image.Image:
    """Place l'image au centre d'un carré blanc pour éviter la coupure du CenterCrop de CLIP."""
    rgb = image.convert("RGB")
    cote = max(rgb.size)
    carre = Image.new("RGB", (cote, cote), "white")
    carre.paste(rgb, ((cote - rgb.width) // 2, (cote - rgb.height) // 2))
    return carre


@torch.inference_mode()
def embed_image(image_path: str | Path) -> list[float]:
    """Encode une image via CLIP ViT-B-32 (padding carré blanc, vecteur 512 dim normalisé)."""
    model, preprocess, _ = _get_clip()
    with Image.open(image_path) as img:
        tensor = preprocess(en_carre(img)).unsqueeze(0)
    feats = model.encode_image(tensor)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return l2_normalize(feats[0].cpu().tolist())


@torch.inference_mode()
def embed_clip_texts(texts: list[str]) -> list[list[float]]:
    """Encode une liste de requêtes courtes dans l'espace multimodal CLIP (512 dim normalisé)."""
    if not texts:
        return []
    model, _, tokenizer = _get_clip()
    feats = model.encode_text(tokenizer(texts))
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return [l2_normalize(row) for row in feats.cpu().tolist()]
