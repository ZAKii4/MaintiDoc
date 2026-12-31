"""Adapte le reranker à nos documents, à partir des paires synthétiques d'entraînement.

Pour chaque question : un bon passage contre des passages proches mais faux, pris uniquement dans
les pages d'entraînement. La table des mots du modèle est gelée (elle représente l'essentiel de ses
poids), ce qui réduit la mémoire. L'époque gardée est celle qui a le meilleur MRR@10 de validation ;
le jeu de test n'est jamais lu ici.

Usage : uv run python -m evaluation.entrainer_reranker
"""

from __future__ import annotations

import json
import random
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from maintidoc import config, reranker, retrieval

from .evaluer_reranker import contains_quote, load_pairs, measure, synthetic_cases
from .generer_paires import SEED, load_passages, split_pages
from .mesures import HERE

EPOCHS = 4
NEGATIVES = 5
QUESTIONS_PER_STEP = 4
LEARNING_RATE = 3e-5


def training_groups() -> list[dict]:
    split = split_pages(load_passages())
    groups = []
    for pair in load_pairs("train"):
        near = retrieval.search_text(pair["question"], k=20)
        negatives = [
            item["content"]
            for item in near
            if split.get((item["filename"], item["page"])) == "train"
            and not contains_quote(pair, item["filename"], item["content"])
        ]
        if negatives:
            groups.append({"question": pair["question"], "bon": pair["passage"], "faux": negatives[:12]})
    return groups


def free_memory() -> None:
    """Rend au système la mémoire gardée par MPS, sinon le Mac finit par utiliser le disque."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main() -> None:
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    started = time.time()
    groups, validation = training_groups(), synthetic_cases("validation")
    print(f"{len(groups)} questions d'entraînement, {len(validation)} de validation ({time.time() - started:.0f} s)", flush=True)

    source, target = config.RERANKER_DIRS["initial"], config.RERANKER_DIRS["adapte"]
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True)
    model = model.float().to(reranker.device())
    model.get_input_embeddings().weight.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.01)
    steps = EPOCHS * -(-len(groups) // QUESTIONS_PER_STEP)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps)))
    )

    best = measure(validation, source)["tout"]
    history = [{"epoque": 0, **best}]
    print("époque 0 (initial) :", best, flush=True)
    free_memory()
    saved = False
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng.shuffle(groups)
        losses = []
        for start in range(0, len(groups), QUESTIONS_PER_STEP):
            batch = groups[start : start + QUESTIONS_PER_STEP]
            total = 0.0
            # Une question à la fois, gradients cumulés : même mise à jour, 4 fois moins de mémoire
            for group in batch:
                passages = [group["bon"], *rng.choices(group["faux"], k=NEGATIVES)]
                inputs = tokenizer(
                    [group["question"]] * len(passages), passages, padding=True, truncation="only_second",
                    max_length=reranker.MAX_TOKENS, pad_to_multiple_of=reranker.PAD_STEP, return_tensors="pt",
                ).to(model.device)  # fmt: skip
                logits = model(**inputs).logits.view(1, -1)
                # Classer le bon passage en tête, et garder des scores utilisables comme seuil
                labels = torch.zeros_like(logits)
                labels[:, 0] = 1.0
                loss = torch.nn.functional.cross_entropy(logits, labels.argmax(dim=1))
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
                (loss / len(batch)).backward()
                total += loss.item() / len(batch)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(total)
            if len(losses) % 20 == 0:
                free_memory()
            if len(losses) % 60 == 0:
                print(f"  étape {len(losses)}, perte {sum(losses[-60:]) / 60:.3f} ({time.time() - started:.0f} s)", flush=True)
        candidate = target.with_name(target.name + ".essai")
        model.save_pretrained(candidate)
        tokenizer.save_pretrained(candidate)
        reranker.load.cache_clear()
        result = measure(validation, candidate)["tout"]
        reranker.load.cache_clear()
        history.append({"epoque": epoch, "perte": round(sum(losses) / len(losses), 4), **result})
        print(f"époque {epoch} : perte {history[-1]['perte']}, validation {result} ({time.time() - started:.0f} s)", flush=True)
        if result["MRR@10"] > best["MRR@10"]:
            best, saved = result, True
            target.mkdir(parents=True, exist_ok=True)
            for file in candidate.iterdir():
                file.replace(target / file.name)
    for file in (candidate.iterdir() if candidate.is_dir() else []):
        file.unlink()
    candidate.rmdir()

    report = {
        "depart": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "questions_entrainement": len(groups), "questions_validation": len(validation),
        "epoques": EPOCHS, "negatifs": NEGATIVES, "taux_apprentissage": LEARNING_RATE, "graine": SEED,
        "historique": history, "modele_enregistre": saved, "duree_s": round(time.time() - started),
    }  # fmt: skip
    output = HERE / "resultats" / "entrainement_reranker.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("modèle enregistré" if saved else "aucune époque ne bat le modèle initial : rien n'est enregistré")


if __name__ == "__main__":
    main()
