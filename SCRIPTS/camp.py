#!/usr/bin/env python3
"""camp — every step of the Sorting LEGOs Challenge is one command.

    python SCRIPTS/camp.py setup --team red
    python SCRIPTS/camp.py add-photos --figure F017 --class droids photo1.jpg photo2.jpg
    python SCRIPTS/camp.py check
    python SCRIPTS/camp.py train [--epochs N]
    python SCRIPTS/camp.py threshold [--set T]
    python SCRIPTS/camp.py export
    python SCRIPTS/camp.py use-instructor-model
    python SCRIPTS/camp.py save --out team_work.zip
    python SCRIPTS/camp.py load [--replace] team_work.zip

Instructor only (the instructor model):
    python SCRIPTS/camp.py add-web-photos
    python SCRIPTS/camp.py build-test-set [--out DATA/test_set.csv]
    python SCRIPTS/camp.py train --test-set DATA/test_set.csv

Your work lives in one folder (default ./work; choose another with --work DIR
before the command, or set CAMP_WORK).
Next session: load your team_work.zip first, then setup.
"""
import argparse
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "SCRIPTS"))

from campkit.check import check                      # noqa: E402
from campkit.export import export_model, use_instructor_model  # noqa: E402
from campkit.paths import CLASSES, Workspace         # noqa: E402
from campkit.photos import add_photos                # noqa: E402
from campkit.setup import setup                      # noqa: E402
from campkit.threshold import load_config, read_predictions, save_threshold, threshold_table  # noqa: E402
from campkit.workzip import load_work, save_work     # noqa: E402


def cmd_setup(ws, a):
    for m in setup(ws, REPO, a.team):
        print(m)
    return 0


def cmd_add_photos(ws, a):
    team = ws.team_file.read_text().strip() if ws.team_file.exists() else "team"
    res = add_photos(ws, [Path(f) for f in a.files], a.figure, a.cls, team)
    print(f"Added {len(res.added)} photo(s) of {a.figure} to {a.cls}.")
    for s in res.skipped:
        if s.lower().endswith((".heic", ".heif")):
            print("  skipped (iPhone HEIC format — export as JPEG, or set iPhone Settings > "
                  f"Camera > Formats > Most Compatible): {s}")
        else:
            print(f"  skipped (not a photo we can read): {s}")
    return 0 if res.added else 1


def cmd_check(ws, a):
    r = check(ws)
    print(f"{'class':<10} {'figures':>7} {'photos':>7}")
    for c in CLASSES:
        print(f"{c:<10} {r.figures_per_class[c]:>7} {r.photos_per_class[c]:>7}")
    tests = sorted(f for f, s in r.split.items() if s == "test")
    print(f"Test figures (kept out of training): {', '.join(tests) or 'none'}")
    if r.ok:
        print("Ready to train.")
        return 0
    print(f"{len(r.problems)} problem(s) to fix:")
    for p in r.problems:
        print(f"  - {p}")
    return 1


def cmd_train(ws, a):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # hide TensorFlow's chatty startup logs
    from campkit.train import train            # TensorFlow loads only for this command
    tiny = dict(weights=None, size=96, alpha=0.35) if a.tiny else {}
    test_set = Path(a.test_set) if a.test_set else None
    r = train(ws, epochs=a.epochs, by_photo=a.by_photo, test_set=test_set, patience=a.patience, **tiny)
    print(f"Test accuracy: {r.accuracy:.0%}  ({r.n_test} test photos, {r.n_train} training photos, "
          f"{r.epochs_run} epochs)")
    if r.test_set:
        print(f"Balanced accuracy: {r.balanced_accuracy:.0%}  (mean of the per-class scores on the "
              f"frozen test set; {r.n_dropped} other photos of test figures left out)")
    if r.validation_used:
        print(f"Used {r.n_val} validation photos from your training figures to pick the best epoch")
        if r.epochs_run < a.epochs:
            print(f"Stopped early at epoch {r.epochs_run} of {a.epochs}")
    elif a.by_photo:
        print(f"Leakage-trap mode: no validation set; trained all {r.epochs_run} epochs")
    else:
        print("Not enough training figures per class for a validation set, "
              f"so it trained all {r.epochs_run} epochs")
    for c, v in r.per_class.items():
        print(f"  {c:<10} {'-' if v is None else f'{v:.0%}'}")
    print(f"Saved: {r.out_dir / 'model.keras'} and {r.out_dir / 'confusion.png'}")
    return 0


def cmd_add_web_photos(ws, a):
    from campkit.webphotos import add_web_photos
    for k, v in add_web_photos(ws, REPO).items():
        print(f"{k}: {v}")
    return 0


def cmd_build_test_set(ws, a):
    from campkit.testset import build_balanced_test_set, write_test_set
    rows = build_balanced_test_set(REPO, per_class=a.per_class)
    write_test_set(Path(a.out), rows)
    print(f"Wrote {len(rows)} test photos ({a.per_class} figures per class) to {a.out}")
    return 0


def cmd_threshold(ws, a):
    table = threshold_table(read_predictions(ws))
    print(f"{'threshold':>9} {'sorted':>6} {'not_sure':>8} {'wrong':>5} {'accuracy':>8} {'score':>5}")
    best = max(table, key=lambda r: (r["score"], r["threshold"]))
    for r in table:
        acc = "-" if r["accuracy"] is None else f"{r['accuracy']:.0%}"
        mark = "  <- best" if r is best else ""
        print(f"{r['threshold']:>9.2f} {r['sorted']:>6} {r['not_sure']:>8} {r['wrong']:>5} "
              f"{acc:>8} {r['score']:>5}{mark}")
    print(f"best score: {best['threshold']:.2f}")
    if a.set is not None:
        save_threshold(ws, a.set)
        print(f"Saved threshold {a.set}")
    return 0


def cmd_export(ws, a):
    print(f"Saved: {export_model(ws)} — give this file to your instructor for the sorter station")
    return 0


def cmd_use_instructor_model(ws, a):
    use_instructor_model(ws)
    if (ws.results_dir / "model_team_backup.keras").exists():
        print("Your own model is saved as results/model_team_backup.keras")
    print(f"Using the instructor's model. Next: camp export (the station uses threshold "
          f"{load_config(ws)['threshold']}; camp threshold needs a model you trained yourself)")
    return 0


def cmd_save(ws, a):
    print(f"Saved: {save_work(ws, Path(a.out))}")
    return 0


def cmd_load(ws, a):
    print(f"Loaded {load_work(ws, Path(a.file), replace=a.replace)} file(s).")
    return 0


def whole_number_at_least_1(flag):
    """argparse type for --epochs / --patience: a plain-English error instead of a crash later."""
    def parse(text):
        try:
            n = int(text)
        except ValueError:
            n = 0
        if n < 1:
            raise argparse.ArgumentTypeError(f"{flag} must be a whole number of at least 1 (got {text!r})")
        return n
    return parse


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="camp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=os.environ.get("CAMP_WORK", "work"), help="your work folder")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("setup", help="get your work folder ready")
    s.add_argument("--team", required=True)
    s.set_defaults(run=cmd_setup)
    s = sub.add_parser("add-photos", help="add photos of ONE figure")
    s.add_argument("--figure", required=True, help="name of the physical figure, e.g. F017")
    s.add_argument("--class", dest="cls", required=True, help=", ".join(CLASSES))
    s.add_argument("files", nargs="+")
    s.set_defaults(run=cmd_add_photos)
    sub.add_parser("check", help="is the data ready to train?").set_defaults(run=cmd_check)
    s = sub.add_parser("train", help="train your model (takes a few minutes)")
    s.add_argument("--epochs", type=whole_number_at_least_1("--epochs"), default=10)
    s.add_argument("--patience", type=whole_number_at_least_1("--patience"), default=3,
                   help="stop after this many epochs without a better validation score")
    s.add_argument("--by-photo", action="store_true", help="Day 2 stretch: the leakage trap")
    s.add_argument("--tiny", action="store_true", help="quick test run without pretrained weights")
    s.add_argument("--test-set", help="instructor: score on this frozen test set (DATA/test_set.csv)")
    s.set_defaults(run=cmd_train)
    sub.add_parser("add-web-photos", help="instructor: add the open-licensed web photos").set_defaults(
        run=cmd_add_web_photos)
    s = sub.add_parser("build-test-set", help="instructor: build the frozen, balanced test set")
    s.add_argument("--out", default=str(REPO / "DATA" / "test_set.csv"))
    s.add_argument("--per-class", type=int, default=4)
    s.set_defaults(run=cmd_build_test_set)
    s = sub.add_parser("threshold", help="choose when your model says Not sure")
    s.add_argument("--set", type=float, help="save this threshold (between 0 and 1)")
    s.set_defaults(run=cmd_threshold)
    sub.add_parser("export", help="pack your model for the sorter station").set_defaults(run=cmd_export)
    sub.add_parser("use-instructor-model", help="Day 2 fallback: use the instructor's model").set_defaults(
        run=cmd_use_instructor_model)
    s = sub.add_parser("save", help="save your work as one zip")
    s.add_argument("--out", default="team_work.zip")
    s.set_defaults(run=cmd_save)
    s = sub.add_parser("load", help="load your work zip")
    s.add_argument("file")
    s.add_argument("--replace", action="store_true", help="overwrite the work already here")
    s.set_defaults(run=cmd_load)
    a = p.parse_args(argv)
    try:
        return a.run(Workspace(Path(a.work)), a)
    except zipfile.BadZipFile:
        print("Problem: that file is not a team_work.zip (choose the zip you saved last time)")
        return 1
    except (ValueError, OSError) as e:
        print(f"Problem: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
