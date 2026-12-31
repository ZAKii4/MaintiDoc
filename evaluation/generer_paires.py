"""Génère des paires question/passage SYNTHÉTIQUES à partir des documents indexés.

Le LLM local propose des questions, chacune avec une citation exacte du passage. Le code rejette
toute paire non vérifiable : citation absente du passage, page inexistante, question en double.
Le travail est enregistré après chaque passage : relancer la commande reprend où elle s'est arrêtée.

Usage : uv run python -m evaluation.generer_paires
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from typing import Any, Literal

import ollama
from pydantic import BaseModel, ValidationError

from maintidoc import config, db

from .mesures import HERE

RAW_PATH = HERE / "donnees" / "paires_brutes.jsonl"
PAIRS_PATH = HERE / "donnees" / "paires_synthetiques.jsonl"
SEED = 20261231
PROMPT = """You write search questions for technicians. Read the passage and write exactly {n} different questions that this passage answers: {fr} in French ("fr") and {en} in English ("en").

Rules:
- Each question must be understandable without the passage. Name the precise subject (equipment, model, procedure). Never write "the passage", "the text", "the figure", "the photo", "the document", "the manual".
- Ask about facts a technician needs, not about the layout, the caption or the title.
- Use your own words, as a user would. Do not copy the sentence.
- "quote" is 4 to 12 consecutive words copied EXACTLY from the passage, that contain the answer.

Document: {title}, page {page}
Passage:
\"\"\"{passage}\"\"\""""
TITLES = {
    config.MANUAL_PDF_PATH.name: "Aviation maintenance manual, safety and ground operations",
    config.ARTICLE_PDF_PATH.name: "Research paper on the Transformer neural network",
}


# « the figure » sans numéro ne veut rien dire hors du passage ; « figure 1-17 » reste accepté
VAGUE = re.compile(
    r"\b(this|the) (passage|text|excerpt|document|manual|caption|page|section)\b"
    r"|\b(this|the) (figure|image|photo|picture|icon|diagram|table)\b(?! \d)"
    r"|\b(ce|cet|cette|le|la|l['’]|du|au) ?(passage|texte|extrait|document|manuel|légende|page|section)\b"
    r"|\b(ce|cet|cette|le|la|l['’]|du|au) ?(figure|image|photo|icône|schéma|tableau)\b(?! \d)",
    re.I,
)


class Item(BaseModel):
    lang: Literal["fr", "en"]
    question: str
    quote: str


class Batch(BaseModel):
    questions: list[Item]


# Les adresses des auteurs, imprimées dans l'article, ne vont pas dans les fichiers suivis
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def normalize(text: str) -> str:
    """Compare sans tenir compte des espaces, de la casse, des tirets et de la ponctuation."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"\w+", text))


def load_passages() -> list[dict[str, Any]]:
    with db.get_connection() as conn:
        rows = conn.execute(
            f"SELECT node_id, text, metadata_->>'filename', (metadata_->>'page')::int, "
            f"metadata_->>'kind' FROM {config.PGVECTOR_DATA_TABLE} ORDER BY node_id;"
        ).fetchall()
    keys = ("passage_id", "passage", "document", "page", "kind")
    return [dict(zip(keys, row)) for row in rows if row[2] in TITLES]


def generate(passages: list[dict[str, Any]]) -> None:
    RAW_PATH.parent.mkdir(exist_ok=True)
    done = set()
    if RAW_PATH.is_file():
        done = {json.loads(line)["passage_id"] for line in RAW_PATH.open(encoding="utf-8")}
    client = ollama.Client(host=config.OLLAMA_BASE_URL)
    todo = [p for p in passages if p["passage_id"] not in done and len(p["passage"].split()) >= 20]
    for number, passage in enumerate(todo, start=1):
        prompt = PROMPT.format(
            n=4 if passage["kind"] == "description_image" else 7,
            fr=2 if passage["kind"] == "description_image" else 4,
            en=2 if passage["kind"] == "description_image" else 3,
            title=TITLES[passage["document"]], page=passage["page"], passage=passage["passage"][:2500]
        )
        response = client.chat(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=Batch.model_json_schema(),
            think=False,
            options={"temperature": 0.3, "seed": SEED, "num_ctx": 8192, "num_predict": 1100},
        )
        try:
            items = [i.model_dump() for i in Batch.model_validate_json(response.message.content).questions]
        except ValidationError:
            items = []  # réponse coupée ou mal formée : gardée comme rejet
        with RAW_PATH.open("a", encoding="utf-8") as file:
            line = {"passage_id": passage["passage_id"], "questions": items}
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"{number}/{len(todo)} {passage['document'][:12]} p.{passage['page']} : {len(items)}", flush=True)


def split_pages(passages: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
    """Répartit les pages, et non les paires : aucune page n'est dans deux jeux (70/15/15)."""
    split: dict[tuple[str, int], str] = {}
    for document in sorted({p["document"] for p in passages}):
        pages = sorted({p["page"] for p in passages if p["document"] == document})
        random.Random(SEED).shuffle(pages)
        held_out = max(1, round(0.15 * len(pages)))
        for rank, page in enumerate(pages):
            name = "test" if rank < held_out else "validation" if rank < 2 * held_out else "train"
            split[(document, page)] = name
    return split


def verify(passages: list[dict[str, Any]]) -> None:
    by_id = {p["passage_id"]: p for p in passages}
    split = split_pages(passages)
    rejected: Counter[str] = Counter()
    seen: set[str] = set()
    pairs: list[dict[str, Any]] = []
    for line in RAW_PATH.open(encoding="utf-8"):
        raw = json.loads(line)
        passage = by_id.get(raw["passage_id"])
        if passage is None:
            rejected["passage absent de l'index"] += len(raw["questions"])
            continue
        for item in raw["questions"]:
            question, quote = item["question"].strip(), normalize(item["quote"])
            if len(quote.split()) < 2 or f" {quote} " not in f" {normalize(passage['passage'])} ":
                rejected["citation absente du passage"] += 1
            elif not 4 <= len(question.split()) <= 40:
                rejected["question trop courte ou trop longue"] += 1
            elif VAGUE.search(question):
                rejected["question dépendante du passage"] += 1
            elif normalize(question) in seen:
                rejected["doublon"] += 1
            else:
                seen.add(normalize(question))
                pairs.append(
                    {
                        "id": f"SYN-{len(pairs) + 1:04d}",
                        "synthetique": True,
                        "jeu": split[(passage["document"], passage["page"])],
                        "langue": item["lang"],
                        "question": question,
                        "citation": item["quote"],
                        **{key: passage[key] for key in ("document", "page", "kind", "passage_id")},
                        "passage": EMAIL.sub("[adresse masquée]", passage["passage"]),
                    }
                )
    with PAIRS_PATH.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs)
    print(f"{len(pairs)} paires gardées :", dict(Counter(p["jeu"] for p in pairs)))
    print("langues :", dict(Counter(p["langue"] for p in pairs)), "types :", dict(Counter(p["kind"] for p in pairs)))
    print("rejets :", dict(rejected))


if __name__ == "__main__":
    indexed = load_passages()
    generate(indexed)
    verify(indexed)
