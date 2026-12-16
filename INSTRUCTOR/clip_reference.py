"""Instructor only: a zero-shot CLIP reference score on the frozen test set.

Owner decision 2026-12-12: CLIP (openai/clip-vit-base-patch32) is reported in the model card as a
REFERENCE only. It never replaces or changes the camp model and is not part of the student
workflow; it has its own requirements (INSTRUCTOR/requirements-clip.txt).

One prompt per class, written from the visual cue in the spec's class table (section 2), fixed
before the run and never tuned on the test photos. Each test photo gets the class whose prompt
has the highest image-text similarity. Usage:

    python INSTRUCTOR/clip_reference.py --out /tmp/clip
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
CLASSES = ["droids", "helmets", "jedi_sith", "aliens", "humans"]
PROMPTS = {
    "droids": "a photo of a LEGO Star Wars droid minifigure with a mechanical body",
    "helmets": "a photo of a LEGO Star Wars minifigure wearing a full helmet that hides the face",
    "jedi_sith": "a photo of a LEGO Star Wars Jedi or Sith minifigure in robes or a hood",
    "aliens": "a photo of a LEGO Star Wars alien minifigure with a non-human head",
    "humans": "a photo of a LEGO Star Wars minifigure with a bare human face and no robes",
}
REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-set", default=str(REPO / "DATA" / "test_set.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.test_set, newline="") as f:
        rows = list(csv.DictReader(f))
    torch.manual_seed(0)
    model = CLIPModel.from_pretrained(MODEL).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
    texts = [PROMPTS[c] for c in CLASSES]

    preds = []
    for r in rows:
        image = Image.open(REPO / r["photo"]).convert("RGB")
        inputs = proc(text=texts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=1)[0].tolist()
        best = max(range(len(CLASSES)), key=lambda i: probs[i])
        preds.append({"photo": r["photo"], "true": r["class"], "predicted": CLASSES[best],
                      **{f"p_{c}": round(p, 4) for c, p in zip(CLASSES, probs)}})

    confusion = [[0] * len(CLASSES) for _ in CLASSES]
    for p in preds:
        confusion[CLASSES.index(p["true"])][CLASSES.index(p["predicted"])] += 1
    per_class = {c: (confusion[i][i] / sum(confusion[i])) if sum(confusion[i]) else None
                 for i, c in enumerate(CLASSES)}
    scored = [v for v in per_class.values() if v is not None]
    report = {
        "model": MODEL,
        "prompts": PROMPTS,
        "n_test": len(preds),
        "accuracy": sum(p["true"] == p["predicted"] for p in preds) / len(preds),
        "balanced_accuracy": sum(scored) / len(scored),
        "per_class": per_class,
        "classes": CLASSES,
        "confusion": confusion,
        "torch": torch.__version__,
    }
    (out / "clip_report.json").write_text(json.dumps(report, indent=1) + "\n")
    with open(out / "clip_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    print(json.dumps({k: report[k] for k in ("n_test", "balanced_accuracy", "per_class")}, indent=1))


if __name__ == "__main__":
    main()
