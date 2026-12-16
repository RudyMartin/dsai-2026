"""camp train — teach the model your 5 classes, then test it on figures it never saw."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import CAMP_TAG
from .check import check
from .dataset import load_arrays, load_train_val, read_split
from .figures import figure_key, read_figures
from .paths import CLASSES, Workspace

REPO_ROOT = Path(__file__).resolve().parent.parent.parent     # the "from DATA/web/..." paths start here


@dataclass
class TrainResult:
    accuracy: float
    per_class: dict
    confusion: list
    n_train: int
    n_test: int
    epochs_run: int
    out_dir: Path
    n_val: int = 0
    validation_used: bool = False      # True when a validation set was used to pick the best epoch
    balanced_accuracy: float | None = None   # only with a frozen test set
    test_set: bool = False
    n_dropped: int = 0


def balanced_class_weights(y) -> dict:
    """n_train / (n_classes_present * count_c) for each class in the training labels, so a
    class with few photos counts as much in training as a class with many."""
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    n, k = int(counts.sum()), len(labels)
    return {int(c): n / (k * int(m)) for c, m in zip(labels, counts)}


def _listed_id(t: dict):
    if t["source"] == "starter":
        return ("starter", t["class"], Path(t["photo"]).name, t["figure_key"])
    return ("web", t["photo"], t["figure_key"])


def _workspace_id(r: dict, key: str):
    name = Path(r.get("photo", "")).name
    if r.get("source") == "starter" and name.startswith("starter_"):
        return ("starter", r["class"], name[len("starter_"):], key)
    if r.get("source") == "web" and (r.get("notes") or "").startswith("from "):
        return ("web", r["notes"][len("from "):], key)
    return None


def _image_hashes(ws: Workspace, fig: dict, photo: str, repo_root: Path) -> set:
    """sha1s of the bytes behind one workspace photo: the workspace file itself and, for a web
    photo, its repo source ("from <path>"). camp add-photos re-encodes, so a web photo's
    workspace bytes differ from its repo bytes; holding both lets repo copies match repo copies
    and workspace copies match workspace copies."""
    from .webphotos import file_sha1
    out = set()
    if (ws.root / photo).is_file():
        out.add(file_sha1(ws.root / photo))
    notes = fig.get("notes") or ""
    if fig.get("source") == "web" and notes.startswith("from "):
        src = Path(repo_root) / notes[len("from "):]
        if src.is_file():
            out.add(file_sha1(src))
    return out


def _apply_test_set(ws: Workspace, test_set: Path, repo_root: Path = REPO_ROOT) -> int:
    """Override camp check's split with the frozen test set, by figure key: the listed photo of
    each test figure is test, every other photo of a test figure is dropped, the rest is train.
    A web photo listed for one figure is also dropped wherever the same image shows another
    figure, and so is any photo whose bytes are identical to a listed test photo's (belt and
    braces behind the web-photo de-duplication). Every listed photo must be in the workspace:
    a missing one is a ValueError, so the test set never shrinks silently. Rewrites
    results/split.csv; returns the number of photos dropped."""
    from .testset import read_test_set
    listed = read_test_set(test_set)
    test_keys = {t["figure_key"] for t in listed}
    wanted = {_listed_id(t) for t in listed}
    listed_web = {t["photo"] for t in listed if t["source"] == "web"}
    info = {r["photo"]: r for r in read_figures(ws.figures_csv)}
    rows, dropped, found, test_hashes = [], 0, set(), set()
    for r in read_split(ws):
        fig = info.get(r["photo"], {})
        key = figure_key(fig)
        wid = _workspace_id(fig, key)
        if key in test_keys and wid in wanted:
            found.add(wid)
            test_hashes |= _image_hashes(ws, fig, r["photo"], repo_root)
            rows.append(dict(r, split="test"))
        elif key in test_keys or (wid is not None and wid[0] == "web" and wid[1] in listed_web):
            dropped += 1
        else:
            rows.append(dict(r, split="train"))
    kept = []
    for r in rows:                     # a copy of a test photo's bytes, under any other figure
        if r["split"] == "train" and _image_hashes(ws, info.get(r["photo"], {}), r["photo"],
                                                   repo_root) & test_hashes:
            dropped += 1
        else:
            kept.append(r)
    rows = kept
    for t in listed:
        if _listed_id(t) not in found:
            raise ValueError(f"test photo missing from your work folder: {t['photo']} "
                             "(run camp add-web-photos?)")
    with (ws.results_dir / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "figure_id", "class", "split"])
        for r in rows:
            w.writerow([r["photo"], r["figure_id"], r["class"], r["split"]])
    return dropped


def _confusion(y_true, y_pred) -> list:
    m = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m.tolist()


def _per_class(y_true, y_pred) -> dict:
    return {c: (float((y_pred[y_true == i] == i).mean()) if (y_true == i).any() else None)
            for i, c in enumerate(CLASSES)}


def _chart(confusion: list, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        ax.imshow(confusion, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("model said")
        ax.set_ylabel("really is")
        top = max(max(row) for row in confusion)
        for i, row in enumerate(confusion):
            for j, v in enumerate(row):
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > top / 2 else "black")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)


def train(ws: Workspace, epochs: int = 10, by_photo: bool = False, weights="imagenet",
          size: int = 224, alpha: float = 1.0, seed: int = 42,
          test_set: Path | None = None, patience: int = 3) -> TrainResult:
    """test_set (instructor model): a frozen test set CSV (DATA/test_set.csv) replaces the
    split camp check makes; the report then adds balanced_accuracy.
    patience: with a validation set, stop after this many epochs without a better val_loss
    (students keep the default 3; the instructor smoke run passes 5)."""
    if test_set is not None and by_photo:
        raise ValueError("the frozen test set splits by figure, so it can't be used with --by-photo")
    report = check(ws)
    if not report.ok:
        raise ValueError("fix the problems camp check lists first, then train again "
                         f"(e.g. {'; '.join(report.problems[:2])})")
    n_dropped = _apply_test_set(ws, Path(test_set)) if test_set is not None else 0
    no_photos = "need photos in both train and test: add more figures, then run camp check"
    split_names = [r["split"] for r in read_split(ws)]       # fail fast, before any slow loading
    if by_photo:
        if len(split_names) < 2:
            raise ValueError(no_photos)
    elif "train" not in split_names or "test" not in split_names:
        raise ValueError(no_photos)
    # Validation comes from training figures only; the test figures are not loaded until after fit.
    x_tr, y_tr, _, x_val, y_val, _ = load_train_val(ws, size, by_photo)
    if len(x_tr) == 0:
        raise ValueError(no_photos)

    import keras                       # imported here so the other camp commands start fast
    from .model import build_model
    keras.utils.set_random_seed(seed)
    model = build_model(weights=weights, size=size, alpha=alpha, seed=seed)
    n_val = int(len(x_val))
    validation_used = n_val > 0
    fit_args = dict(validation_data=(x_val, y_val),
                    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                             restore_best_weights=True)]
                    ) if validation_used else {}
    class_weight = balanced_class_weights(y_tr)
    history = model.fit(x_tr, y_tr, epochs=epochs, batch_size=min(32, len(x_tr)), verbose=2,
                        class_weight=class_weight, **fit_args)

    x_te, y_te, p_te = load_arrays(ws, "test", size, by_photo)    # first use of the test figures
    if len(x_te) == 0:
        raise ValueError(no_photos)
    probs = model.predict(x_te, verbose=0)
    pred = probs.argmax(axis=1)
    confusion = _confusion(y_te, pred)
    accuracy = float((pred == y_te).mean())
    per_class = _per_class(y_te, pred)
    scored = [v for v in per_class.values() if v is not None]
    balanced = float(np.mean(scored)) if test_set is not None else None

    out = ws.results_dir / "by_photo" if by_photo else ws.results_dir
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    epochs_run = len(history.history["loss"])
    report_json = {
        "accuracy": accuracy, "per_class": per_class, "confusion": confusion,
        "classes": list(CLASSES), "n_train": int(len(x_tr)), "n_test": int(len(x_te)),
        "n_val": n_val, "validation_used": validation_used, "epochs_run": epochs_run, "patience": patience,
        "split": "photo" if by_photo else "figure", "camp_tag": CAMP_TAG,
        "class_weights": {CLASSES[c]: w for c, w in class_weight.items()},
    }
    if test_set is not None:
        report_json.update(test_set=True, balanced_accuracy=balanced, n_dropped=n_dropped)
    (out / "train_report.json").write_text(json.dumps(report_json, indent=1))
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
    if test_set is not None:
        title = f"Balanced accuracy {balanced:.0%} (frozen test set)"
    else:
        title = f"Test accuracy {accuracy:.0%} ({'split by photo: LEAKAGE TRAP' if by_photo else 'split by figure'})"
    _chart(confusion, out / "confusion.png", title)
    return TrainResult(accuracy, per_class, confusion, int(len(x_tr)), int(len(x_te)), epochs_run, out,
                       n_val, validation_used, balanced, test_set is not None, n_dropped)
