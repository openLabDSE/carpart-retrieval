#!/usr/bin/env python3
"""A6 risk-coverage figure: coverage of known parts against FAR on test unknowns, per arm (seed 42).

Reads <results>/<arm>_s42/curve_a<alpha>.csv (columns threshold, coverage_known, FAR_near_test, FAR_far_test, ...).
Frozen A is <results>/A_frozen/. Usage: python scripts/plot_a6_curves.py [--results DIR] [--out DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ARMS = [("A frozen", "A_frozen", "0.00", "#7f7f7f"), ("B (alpha 1)", "B_s42", "1.00", "#c0392b"),
        ("D (B, alpha 0.5)", "B_s42", "0.50", "#e67e22"), ("C (alpha 1)", "C_s42", "1.00", "#1f77b4"),
        ("E (C, alpha 0.5)", "C_s42", "0.50", "#2ca02c")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("D:/car_search_data/results/a6"))
    ap.add_argument("--out", type=Path, default=Path("D:/car_search_data/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, title in ((axs[0], "FAR_near_test", "near unknowns (car parts)"), (axs[1], "FAR_far_test", "far unknowns (motorcycle)")):
        for label, d, al, c in ARMS:
            f = a.results / d / f"curve_a{al}.csv"
            if not f.exists():
                print("missing", f)
                continue
            df = pd.read_csv(f).sort_values(col)
            ax.plot(df[col], df["coverage_known"], color=c, label=label)
        ax.axvline(0.05, color="k", ls=":", lw=1)
        ax.set_xlabel(f"false accept rate, {title}, test")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("coverage of known parts (answered)")
    axs[0].legend(loc="lower right")
    fig.suptitle("A6 risk-coverage, seed 42 (dotted: FAR = 5%)")
    fig.tight_layout()
    fig.savefig(a.out / "a6_risk_coverage.png", dpi=160)
    print("wrote", a.out / "a6_risk_coverage.png")


if __name__ == "__main__":
    main()
