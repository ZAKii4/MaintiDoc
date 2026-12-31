"""Configuration centrale de MaintiDoc (variables d'environnement et constantes)."""

from __future__ import annotations

import filecmp
import os
import re
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from dotenv import load_dotenv

MAINTIDOC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MAINTIDOC_DIR.parent

load_dotenv(PROJECT_ROOT / ".env", override=False)

# PostgreSQL 17 écoute sur le port 5433 sur cette machine Homebrew (postgresql@14 occupe la conf 5432)
MAINTIDOC_DSN: str = os.getenv("MAINTIDOC_DSN", "postgresql://localhost:5433/maintidoc")
OLLAMA_BASE_URL: str = os.getenv("MAINTIDOC_OLLAMA_URL", "http://localhost:11434")

# Modèles
LLM_MODEL: str = os.getenv("MAINTIDOC_LLM_MODEL", "qwen3:8b")
VLM_MODEL: str = os.getenv("MAINTIDOC_VLM_MODEL", "qwen2.5vl:3b")
TEXT_EMBED_MODEL: str = os.getenv("MAINTIDOC_EMBED_MODEL", "mxbai-embed-large")
TEXT_EMBED_DIM: int = 1024
# Consigne ajoutée aux requêtes ; bge-m3 n'en utilise pas
QUERY_INSTRUCTIONS: dict[str, str] = {
    "mxbai-embed-large": "Represent this sentence for searching relevant passages:"
}

CLIP_MODEL_NAME: str = os.getenv("MAINTIDOC_CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED: str = os.getenv("MAINTIDOC_CLIP_PRETRAINED", "laion2b_s34b_b79k")
CLIP_EMBED_DIM: int = 512

# Table PGVectorStore LlamaIndex -> crée public.data_maintidoc_chunks
# Chaque modèle d'embedding a sa table : leurs vecteurs ne sont pas comparables entre eux.
def chunk_table(model: str) -> str:
    """Nom de la table des fragments d'un modèle (mxbai garde le nom d'origine)."""
    if model.startswith("mxbai-embed-large"):
        return "maintidoc_chunks"
    return "maintidoc_chunks_" + re.sub(r"\W+", "_", model.split(":")[0].lower())


PGVECTOR_TABLE: str = chunk_table(TEXT_EMBED_MODEL)
PGVECTOR_DATA_TABLE: str = f"data_{PGVECTOR_TABLE}"

# Gouvernance et contrôle d'accès (SPEC.md §8.1)
ACCESS_LEVELS: tuple[str, ...] = ("public", "technicien", "responsable")
ACCESS_RANK: dict[str, int] = {"public": 0, "technicien": 1, "responsable": 2}
DEFAULT_DOC_VERSION: str = "v1"
DEFAULT_DOC_ACCESS_LEVEL: str = "public"
DEFAULT_USER_ACCESS_LEVEL: str = os.getenv("MAINTIDOC_USER_LEVEL", "technicien")

# Types de fragments textuels indexés dans PGVectorStore
VALID_TEXT_KINDS: tuple[str, ...] = ("texte", "tableau", "description_image")

# Limites agent (SPEC.md §4 et §8.4)
MAX_TOOL_CALLS: int = 3
AGENT_RECURSION_LIMIT: int = 10

# Reranker : « adapte » (réglé sur nos documents), « initial » (modèle public) ou « aucun »
RERANKER: str = os.getenv("MAINTIDOC_RERANKER", "initial")
MODELS_DIR: Path = Path(os.getenv("MAINTIDOC_MODELS_DIR") or PROJECT_ROOT / "models")
RERANKER_DIRS: dict[str, Path] = {
    "initial": MODELS_DIR / "mmarco-mMiniLMv2",
    "adapte": MODELS_DIR / "reranker-maintidoc",
}
RERANKER_SOURCE: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_REVISION: str = "1427fd652930e4ba29e8149678df786c240d8825"

# Répertoires locaux (gitignorés pour data/ et logs/)
DATA_DIR: Path = MAINTIDOC_DIR / "data"
IMAGES_DIR: Path = DATA_DIR / "images"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
CACHE_DIR: Path = DATA_DIR / "cache"
LOGS_DIR: Path = MAINTIDOC_DIR / "logs"
AGENT_LOG_PATH: Path = LOGS_DIR / "agent.jsonl"

# Documents fournis : le manuel de la FAA (domaine public) est le document par défaut
MANUAL_PDF_PATH: Path = PROJECT_ROOT / "pdfs" / "faa_amt_general_ch1.pdf"
ARTICLE_PDF_PATH: Path = PROJECT_ROOT / "pdfs" / "attention is all you need.pdf"
DEFAULT_PDF_PATH: Path = MANUAL_PDF_PATH
MANUAL_ACCESS_LEVEL: str = "technicien"


def default_access_level(pdf_path: str | Path) -> str:
    """Niveau d'accès par défaut d'un PDF : le manuel, même copié, est réservé aux techniciens."""
    path = Path(pdf_path)
    is_manual = (
        path.is_file()
        and MANUAL_PDF_PATH.is_file()
        and filecmp.cmp(path, MANUAL_PDF_PATH, shallow=False)
    )
    return MANUAL_ACCESS_LEVEL if is_manual else DEFAULT_DOC_ACCESS_LEVEL


def ensure_Runtime_dirs() -> None:
    """Crée les répertoires de travail nécessaires."""
    for folder in (DATA_DIR, IMAGES_DIR, UPLOADS_DIR, CACHE_DIR, LOGS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def validate_access_level(level: str) -> str:
    """Valide un niveau d'accès parmi ('public', 'technicien', 'responsable')."""
    normalized = (level or "").strip().lower()
    if normalized not in ACCESS_RANK:
        raise ValueError(
            f"Niveau d'accès invalide : {level!r}. Valeurs autorisées : {ACCESS_LEVELS}."
        )
    return normalized


def allowed_access_levels(user_level: str) -> list[str]:
    """Renvoie la liste des niveaux accessibles pour un niveau utilisateur donné."""
    lvl = validate_access_level(user_level)
    max_rank = ACCESS_RANK[lvl]
    return [name for name, rank in ACCESS_RANK.items() if rank <= max_rank]


def redact_dsn(dsn: str | None = None) -> str:
    """Masque tout identifiant/mot de passe d'un DSN (jamais de secret dans les logs ou l'UI)."""
    raw = dsn or MAINTIDOC_DSN
    try:
        parsed = urlparse(raw)
        host = parsed.hostname or "localhost"
        port = f":{parsed.port}" if parsed.port else ""
        netloc = f"***@{host}{port}" if (parsed.username or parsed.password) else f"{host}{port}"
        return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))
    except Exception:
        return "<dsn-masque>"
