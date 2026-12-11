"""camp train — teach the model your 5 classes, then test it on figures it never saw."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CAMP_TAG
from .check import check
from .dataset import load_arrays
from .paths import CLASSES, Workspace


@dataclass
class TrainResult:
    accuracy: float
    per_class: dict
    confusion: list
    n_train: int
    n_test: int
    epochs_run: int
    out_dir: Path


def _confusion(y_true, y_pred) -> list:
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m.tolist()


def _chart(confusion: list, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("model said")
    ax.set_ylabel("really is")
    for i, row in enumerate(confusion):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(ws: Workspace, epochs: int = 10, by_photo: bool = False, weights="imagenet",
          size: int = 224, alpha: float = 1.0, seed: int = 42) -> TrainResult:
    report = check(ws)
    if not report.ok:
        raise ValueError("fix the problems camp check lists first, then train again")
    x_tr, y_tr, _ = load_arrays(ws, "train", size, by_photo)
    x_te, y_te, p_te = load_arrays(ws, "test", size, by_photo)
    if len(x_te) == 0 or len(x_tr) == 0:
        raise ValueError("need photos in both train and test: add more figures, then run camp check")

    import keras                       # imported here so the other camp commands start fast
    from .model import build_model
    keras.utils.set_random_seed(seed)
    model = build_model(weights=weights, size=size, alpha=alpha, seed=seed)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model.fit(x_tr, y_tr, validation_data=(x_te, y_te), epochs=epochs,
                        batch_size=min(32, len(x_tr)), callbacks=[stop], verbose=2)

    probs = model.predict(x_te, verbose=0)
    pred = probs.argmax(axis=1)
    confusion = _confusion(y_te, pred)
    accuracy = float((pred == y_te).mean())
    per_class = {c: (float((pred[y_te == i] == i).mean()) if (y_te == i).any() else None)
                 for i, c in enumerate(CLASSES)}

    out = ws.results_dir / "by_photo" if by_photo else ws.results_dir
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    epochs_run = len(history.history["loss"])
    (out / "train_report.json").write_text(json.dumps({
        "accuracy": accuracy, "per_class": per_class, "confusion": confusion,
        "classes": list(CLASSES), "n_train": int(len(x_tr)), "n_test": int(len(x_te)),
        "epochs_run": epochs_run, "split": "photo" if by_photo else "figure", "camp_tag": CAMP_TAG,
    }, indent=1))
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "true", "predicted", "confidence", *(f"p_{c}" for c in CLASSES)])
        for photo, t, p, row in zip(p_te, y_te, pred, probs):
            w.writerow([photo, CLASSES[t], CLASSES[p], f"{row[p]:.4f}", *(f"{v:.4f}" for v in row)])
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(history.history)
        w.writerow(["epoch", *keys])
        for e in range(epochs_run):
            w.writerow([e + 1, *(f"{history.history[k][e]:.4f}" for k in keys)])
    _chart(confusion, out / "confusion.png",
           f"Test accuracy {accuracy:.0%} ({'split by photo: LEAKAGE TRAP' if by_photo else 'split by figure'})")
    return TrainResult(accuracy, per_class, confusion, int(len(x_tr)), int(len(x_te)), epochs_run, out)
