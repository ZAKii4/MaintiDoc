"""Analyse de photo sur des images SYNTHÉTIQUES : figures du manuel modifiées, et images hors sujet.

- recadrée : figure tournée, assombrie et coupée ; on compte les photos reconnues, celles qui donnent
  une demande de précision, et les erreurs (mauvais nom affirmé) ;
- floue ou très floue : une précision doit être demandée.

Les 6 premières figures ont servi à régler les contrôles. Les 5 suivantes n'ont servi à rien d'autre.

Usage : uv run python -m evaluation.evaluer_photos
"""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

from maintidoc import agent, config, db, photo

from .mesures import HERE

TUNING = {
    "Figure 1-1.": ("bottle", "tank", "cylinder"),
    "Figure 1-4.": ("extinguisher",),
    "Figure 1-12.": ("wheel", "chock", "tire", "landing gear"),
    "Figure 1-19.": ("tractor", "tug", "tow", "vehicle"),
    "Figure 1-27.": ("power", "generator"),
    "Figure 1-30.": ("start", "air unit", "compressor"),
}
NEW = {
    "Figure 1-20.": ("tow", "bar"),
    "Figure 1-21.": ("tractor", "tug", "tow", "vehicle"),
    "Figure 1-28.": ("power", "generator"),
    "Figure 1-29.": ("hydraulic", "power", "pump"),
    "Figure 1-33.": ("fuel", "refuel"),
}


def main() -> None:
    with db.get_connection() as conn:
        rows = conn.execute("SELECT legende, chemin FROM images_clip WHERE source LIKE 'faa_amt%';").fetchall()
    results = []
    with tempfile.TemporaryDirectory() as folder:
        for figure, names in {**TUNING, **NEW}.items():
            source = config.PROJECT_ROOT / next(path for caption, path in rows if caption.startswith(figure))
            with Image.open(source) as opened:
                image = opened.convert("RGB")
            w, h = image.size
            changed = {
                "recadrée": ImageEnhance.Brightness(image.crop((w // 10, h // 10, w * 9 // 10, h * 9 // 10)).rotate(6, expand=True, fillcolor="gray")).enhance(0.8),
                "floue": image.filter(ImageFilter.GaussianBlur(max(w, h) / 60)),
                "très floue": image.resize((10, 10)).resize((400, 400)).filter(ImageFilter.GaussianBlur(25)),
            }
            for kind, picture in changed.items():
                path = Path(folder) / f"{len(results)}.png"
                picture.save(path)
                started = time.time()
                analysis, _ = photo.analyze(path, user_level="technicien", relevant_score=agent.RELEVANT_SCORE)
                named = any(name in analysis.equipement.lower() for name in names)
                asked = analysis.statut == "ambigue"
                outcome = "précision demandée" if asked else "reconnue" if named or analysis.statut == "figure_connue" else "ERREUR"
                results.append({"figure": figure, "reglage": figure in TUNING, "image": kind, "statut": analysis.statut, "equipement": analysis.equipement, "issue": outcome, "duree": round(time.time() - started, 1)})
                print(results[-1], flush=True)
    summary = {
        f"{kind}, {name}": dict(Counter(r["issue"] for r in results if r["image"] == kind and r["reglage"] == tuning))
        for kind in ("recadrée", "floue", "très floue")
        for name, tuning in (("figures de réglage", True), ("figures nouvelles", False))
    }
    print(summary)
    (HERE / "resultats" / "photos.json").write_text(
        json.dumps({"synthetique": True, "resume": summary, "details": results}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
