"""Écrit docs/VERSIONS.md : modèles, prompts et dépendances réellement utilisés.

Un prompt modifié change d'empreinte : relancer ce script montre donc tout changement dans Git.

Usage : uv run python -m scripts.versions
"""

from __future__ import annotations

import hashlib
import tomllib
from importlib.metadata import version

import ollama

from evaluation import generer_paires
from maintidoc import agent, config, photo, vision, workflow

PROMPTS = {
    "Agent (système)": agent.SYSTEM_PROMPT,
    "Traduction de la requête": agent.TRANSLATE_PROMPT,
    "Reformulation avec la question précédente": agent.REWRITE_PROMPT,
    "Étiquettes d'une figure": vision.VLM_PROMPT,
    "Description d'une photo": vision.PHOTO_PROMPT,
    "Nom d'un équipement": photo.READING_PROMPT,
    "Brouillon de ticket": workflow.DRAFT_PROMPT,
    "Paires synthétiques": generer_paires.PROMPT,
}


def main() -> None:
    local = {model.model.removesuffix(":latest"): model for model in ollama.Client(config.OLLAMA_BASE_URL).list().models}
    lines = ["# Versions", "", "Fichier produit par `uv run python -m scripts.versions`.", "", "## Modèles", "", "| Rôle | Modèle | Version |", "| --- | --- | --- |"]
    for role, name in (("Réponse", config.LLM_MODEL), ("Vision", config.VLM_MODEL), ("Embeddings de texte", config.TEXT_EMBED_MODEL)):
        lines.append(f"| {role} | `{name}` (Ollama) | `{local[name].digest[:12]}` |")
    lines.append(f"| Embeddings d'images | `{config.CLIP_MODEL_NAME}` (open_clip) | `{config.CLIP_PRETRAINED}` |")
    lines.append(f"| Reranker | `{config.RERANKER_SOURCE}` | `{config.RERANKER_REVISION[:12]}` |")
    lines += ["", "## Prompts", "", "Les 12 premiers caractères du SHA-256 de chaque prompt. Le texte est dans le code.", "", "| Prompt | Empreinte |", "| --- | --- |"]
    lines += [f"| {name} | `{hashlib.sha256(text.encode()).hexdigest()[:12]}` |" for name, text in PROMPTS.items()]
    lines += ["", "## Dépendances directes", "", "Les versions de toutes les dépendances sont figées dans `uv.lock`.", "", "| Paquet | Version |", "| --- | --- |"]
    project = tomllib.loads((config.PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for requirement in project["dependencies"]:
        name = requirement.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip()
        lines.append(f"| {name} | {version(name)} |")
    (config.PROJECT_ROOT / "docs" / "VERSIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
