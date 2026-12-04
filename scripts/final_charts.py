"""
final_charts.py - make the two summary charts for the final presentation.

What this does:
    Reads the predictions that scripts/evaluate.py already saved (runs/<run>/eval/<split>/
    predictions.csv) and draws:
      1. baseline_vs_ours.png   test accuracy of the baseline (tiny CNN from scratch) next to
                                our model (pretrained MobileNetV3), on every test set
      2. threshold_tradeoff.png what the confidence threshold does: as it rises, the model says
                                "unknown" more often, so a named shape is more often right
                                (precision, fewer false alarms) but more real shapes are missed
                                (recall). The chosen threshold (config: 0.6) is marked.
    It trains nothing and changes no data; it only reads CSV files and saves PNGs.

Why:
    The rubric asks for a comparison against a baseline (CLAUDE.md §8) and for the threshold
    to be chosen from the precision-recall analysis (§8 item 5).

Usage (bash and PowerShell):
    python scripts/final_charts.py --ours runs/<our run> --baseline runs/<baseline run> --out results/final
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHAPES = ["triangle", "quadrilateral", "ellipse"]   # the three named shapes (alarms)
TEST_SETS = [                                        # (folder name, label on the chart)
    ("test", "Public test\n(11,922)"),
    ("test_busy", "Cluttered test\n(2,000)"),
    ("test_own", "Our phone photos\n(single shapes)"),
    ("test_own_overlap", "Our photos:\noverlapping shapes"),
    ("test_novel_shapes", "Never-seen shapes\n(hearts, A's)"),
]


def accuracy(run: Path, split: str) -> float | None:
    """Share of images whose top answer (no threshold) matches the true label."""
    path = run / "eval" / split / "predictions.csv"
    if not path.exists():
        return None
    p = pd.read_csv(path)
    return float((p["true"] == p["predicted"]).mean())


def baseline_chart(ours: Path, baseline: Path, out: Path) -> None:
    labels = [label for _, label in TEST_SETS]
    ours_acc = [accuracy(ours, s) or 0 for s, _ in TEST_SETS]
    base_acc = [accuracy(baseline, s) or 0 for s, _ in TEST_SETS]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 5))
    bars_b = ax.bar(x - 0.2, [a * 100 for a in base_acc], 0.4, label="Baseline: tiny CNN from scratch", color="#9aa5b1")
    bars_o = ax.bar(x + 0.2, [a * 100 for a in ours_acc], 0.4, label="Ours: pretrained MobileNetV3", color="#2b6cb0")
    for bars in (bars_b, bars_o):
        ax.bar_label(bars, fmt="%.0f%%", fontsize=9, padding=2)
    ax.axhline(90, color="#c53030", linestyle="--", linewidth=1)
    ax.text(len(labels) - 0.5, 91, "90% target", color="#c53030", ha="right", fontsize=9)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Same training data, same test images: baseline vs our model")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "baseline_vs_ours.png", dpi=150)
    plt.close(fig)


def threshold_chart(ours: Path, out: Path, chosen: float) -> None:
    """Precision and recall of 'a shape was named' (any of the 3 shapes) as the threshold changes.

    Below the threshold the app says unknown_symbol, so:
      precision = of the times it NAMES a shape, how often that name is right (few false alarms)
      recall    = of the real shapes, how many it names correctly (few misses)
    """
    p = pd.read_csv(ours / "eval" / "test" / "predictions.csv")
    thresholds = np.linspace(0.25, 0.99, 75)
    precision, recall = [], []
    for t in thresholds:
        named = p["predicted"].isin(SHAPES) & (p["confidence"] >= t)   # the app commits to a shape
        correct = named & (p["predicted"] == p["true"])
        precision.append(correct.sum() / max(named.sum(), 1))
        recall.append(correct.sum() / max(p["true"].isin(SHAPES).sum(), 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, np.array(precision) * 100, label="Precision: when it names a shape, it is right")
    ax.plot(thresholds, np.array(recall) * 100, label="Recall: real shapes it names correctly")
    ax.axvline(chosen, color="#c53030", linestyle="--", linewidth=1)
    i = int(np.argmin(abs(thresholds - chosen)))
    ax.text(chosen + 0.01, 60,
            f"chosen threshold {chosen}\nprecision {precision[i]:.1%}\nrecall {recall[i]:.1%}", color="#c53030", fontsize=9)
    # Why the cliff near 0.9: label smoothing (CLAUDE.md §7) keeps the model from ever being
    # 100% sure, so its top confidence tops out a little above 0.9.
    ax.set_xlabel("Confidence threshold (below it, the app says unknown)")
    ax.set_ylabel("%")
    ax.set_ylim(min(min(recall), min(precision)) * 100 - 8, 100.5)
    ax.set_title("Confidence threshold trade-off (public test set, 11,922 images)")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "threshold_tradeoff.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summary charts for the final presentation.")
    parser.add_argument("--ours", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/final"), type=Path)
    parser.add_argument("--threshold", default=0.6, type=float, help="the chosen threshold (config)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline_chart(args.ours, args.baseline, args.out)
    threshold_chart(args.ours, args.out, args.threshold)
    print(f"Saved baseline_vs_ours.png and threshold_tradeoff.png to {args.out}")


if __name__ == "__main__":
    main()
