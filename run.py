"""Recompute the complete fixed-threshold benchmark and compare it to the release."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from digits import features, nearest, read_archive
from selective import cutoff, outcomes, paired, summary

TARGETS = (70, 80, 90, 95, 100)
OFFSETS = range(-4, 5)
ROOT = Path(__file__).resolve().parent


def evaluate(panels):
    x_train, y_train = panels["tra"]
    clean_cal = features(panels["cv"][0], 0)
    for model, views in (("clean", [0]), ("augmented", [-2, 0, 2])):
        x = np.concatenate([features(x_train, offset) for offset in views])
        y = np.tile(y_train, len(views))
        _, calibration = nearest(x, y, clean_cal)
        thresholds = {target: cutoff(calibration, target / 100) for target in TARGETS}
        for split in ("windep", "wdep"):
            images, truth = panels[split]
            ink = images.sum(axis=(1, 2))
            intact = (images[:, :, :4].sum(axis=(1, 2)) +
                      images[:, :, -4:].sum(axis=(1, 2))) == 0
            reference = nearest(x, y, features(images, 0))
            for dx in OFFSETS:
                inputs = features(images, dx)
                pred, score = nearest(x, y, inputs) if dx else reference
                clipped = inputs.sum(axis=1) != ink
                for target, threshold in thresholds.items():
                    clean = outcomes(truth, *reference, threshold)
                    current = outcomes(truth, pred, score, threshold)
                    for subset, mask in (("all", np.ones(len(truth), bool)), ("intact", intact)):
                        yield {
                            "model": model, "split": split, "subset": subset,
                            "dx": dx, "target_pct": target,
                            "cutoff": "all" if target == 100 else f"{threshold:.12f}",
                            "cal_accepted": int((calibration >= threshold).sum()),
                            "clipped": int(clipped[mask].sum()),
                            "forced_errors": int((truth[mask] != pred[mask]).sum()),
                            **summary(current[mask]),
                            **paired(clean[mask], current[mask]),
                        }


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else v
                         for k, v in row.items()})
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("digits.zip"))
    parser.add_argument("--fetch", action="store_true", help="download from UCI if absent")
    parser.add_argument("--output", type=Path, help="write a new CSV instead of verifying")
    args = parser.parse_args()
    rows = list(evaluate(read_archive(args.archive, args.fetch)))
    data = table(rows)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as output:
            output.write(data)
        print(f"Wrote {len(rows)} cells to {args.output}")
    elif data != (ROOT / "results.csv").read_text(encoding="utf-8"):
        raise SystemExit("Mismatch against results.csv. Use --output to inspect a separate copy.")
    else:
        print(f"Verified all {len(rows)} cells against results.csv.")
    for row in rows:
        if (row["split"], row["subset"], row["target_pct"]) == ("windep", "all", 90):
            rate = row["selective_error"]
            error = "undefined" if rate is None else f"{rate:.2%}"
            print(f"{row['model']:10s} dx={row['dx']:+d}  "
                  f"answered {row['accepted']:4d}/{row['n']}  "
                  f"wrong {row['errors']:3d}  error among answers {error}")


if __name__ == "__main__":
    main()
