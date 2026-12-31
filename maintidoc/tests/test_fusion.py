"""Fusion par rang et reranker, sans LLM ni modèle."""

from __future__ import annotations

from pathlib import Path

import pytest

from maintidoc import config, fusion, reranker


def _item(name: str, score: float, kind: str = "texte", **extra: str) -> dict:
    return {"id": name, "score": score, "kind": kind, "content": name, **extra}


def test_rank_fusion_ignores_incomparable_scores_and_joins_the_same_figure() -> None:
    texts = [_item("a", 0.9), _item("b", 0.8), _item("d", 0.7, "description_image", image_id="fig")]
    clip = [_item("fig", 0.31, "image", image_id="fig"), _item("autre", 0.30, "image", image_id="autre")]
    fused = fusion.reciprocal_rank_fusion([texts, clip], 10)
    # La figure est 3e d'un côté et 1re de l'autre : elle passe devant, une seule fois, avec sa description
    assert [i["id"] for i in fused] == ["d", "a", "b", "autre"]
    assert fused[0]["kind"] == "description_image" and fused[0]["score"] == 0.7
    assert fused[0]["fusion"] == pytest.approx(1 / 63 + 1 / 61)


def test_every_search_uses_the_access_level(monkeypatch: pytest.MonkeyPatch) -> None:
    levels: list[str] = []

    def search(*_args: object, user_level: str, **_kwargs: object) -> list[dict]:
        levels.append(user_level)
        return []

    monkeypatch.setattr(fusion.retrieval, "search_text", search)
    monkeypatch.setattr(fusion.retrieval, "search_images", search)
    monkeypatch.setattr(fusion.reranker, "active_folder", lambda: Path("x"))
    for kinds, searches in ((None, 7), (["image"], 3)):
        levels.clear()
        assert fusion.search(["question", "query"], "query", kinds, user_level="public") == []
        assert len(levels) == searches and set(levels) == {"public"}
    # Sans reranker : une recherche par langue
    monkeypatch.setattr(fusion.reranker, "active_folder", lambda: None)
    levels.clear()
    fusion.search(["question", "query"], "query", user_level="public")
    assert levels == ["public"] * 2


def test_rerank_uses_the_best_language_and_keeps_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    notes = {"fr": [0.1, 0.2, 0.3], "en": [0.9, 0.1, 0.1]}
    monkeypatch.setattr(reranker, "score", lambda query, texts, folder: notes[query])
    ranked = reranker.rerank(["fr", "en"], [_item("a", 0.5), _item("b", 0.6), _item("c", 0.7)], 2, Path("x"))
    assert [(i["id"], i["rerank"], i["score"]) for i in ranked] == [("a", 0.9, 0.5), ("c", 0.3, 0.7)]


def test_missing_reranker_falls_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folders = {"initial": tmp_path / "initial", "adapte": tmp_path / "adapte"}
    monkeypatch.setattr(config, "RERANKER_DIRS", folders)
    reranker._find.cache_clear()
    assert reranker._find("adapte") is None
    items = [_item("a", 0.5), _item("b", 0.9)]
    monkeypatch.setattr(config, "RERANKER", "aucun")
    assert reranker.rerank(["q"], items, 2) == items
    folders["initial"].mkdir()
    (folders["initial"] / "config.json").write_text("{}")
    reranker._find.cache_clear()
    assert reranker._find("adapte") == folders["initial"]
    reranker._find.cache_clear()


def test_each_embedding_model_has_its_own_table() -> None:
    assert config.chunk_table("mxbai-embed-large") == "maintidoc_chunks"
    assert config.chunk_table("bge-m3:latest") == "maintidoc_chunks_bge_m3"
