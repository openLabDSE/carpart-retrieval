#!/usr/bin/env python3
"""Thesis figures 6.1 (A1 regions) and 6.3 (A6 risk-coverage, mean over seeds) from saved results.

A6 reads <rescore>/<arm>_s<seed>/scores_a<alpha>.csv (written by eval_a6.py: id, kind, split, score, correct).
Usage: python scripts/plot_thesis_figures.py [--out DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RESCORE = Path("D:/car_search_data/results/a6_rescore")
ARMS = [("A frozen", "A_frozen", "0.00", [None], "#7f7f7f"), ("B full fine-tune", "B", "1.00", [42, 43, 44], "#c0392b"),
        ("D blend A,B (main)", "B", "0.50", [42, 43, 44], "#e67e22"), ("C LP-FT", "C", "1.00", [42, 43, 44], "#1f77b4")]
FAR_GRID = np.linspace(0, 0.2, 201)
COV_GRID = np.linspace(0.05, 1, 96)


def curves(df):
    kn = df[df.kind == "known"]
    sk, ok = kn.score.values, kn.correct.astype(float).values
    near = df[(df.kind == "near") & (df.split == "test")].score.values
    far = df[(df.kind == "far") & (df.split == "test")].score.values
    ts = np.linspace(min(sk.min(), near.min(), far.min()), max(sk.max(), near.max(), far.max()), 600)
    cov = np.array([(sk > t).mean() for t in ts])
    out = {}
    for name, u in (("near", near), ("far", far)):
        f = np.array([(u > t).mean() for t in ts])  # FAR falls as t rises
        out[name] = np.interp(FAR_GRID, f[::-1], cov[::-1])
    risk = np.array([1 - ok[sk > t].mean() if (sk > t).any() else 0.0 for t in ts])
    out["risk"] = np.interp(COV_GRID, cov[::-1], risk[::-1])
    return out


def a6(out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for label, p, al, seeds, c in ARMS:
        cs = []
        for sd in seeds:
            f = RESCORE / (p if sd is None else f"{p}_s{sd}") / f"scores_a{al}.csv"
            cs.append(curves(pd.read_csv(f, dtype={"id": str})))
        for ax, key, x in ((axs[0], "near", FAR_GRID), (axs[1], "far", FAR_GRID), (axs[2], "risk", COV_GRID)):
            m = np.mean([q[key] for q in cs], 0)
            ax.plot(x, m, color=c, label=label)
            if len(cs) > 1:
                ax.fill_between(x, np.min([q[key] for q in cs], 0), np.max([q[key] for q in cs], 0), color=c, alpha=0.15)
    for ax, t in ((axs[0], "near unknowns (car parts, 98 test)"), (axs[1], "far unknowns (motorcycle, 270 test)")):
        ax.axvline(0.05, color="k", ls=":", lw=1)
        ax.set_xlabel("false accept rate on test unknowns")
        ax.set_ylabel("coverage of known parts (answered)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axs[2].set_xlabel("coverage of known parts (answered)")
    axs[2].set_ylabel("risk (top-1 error among answered)")
    axs[2].set_title("risk-coverage, known parts")
    axs[2].grid(alpha=0.3)
    axs[0].legend(loc="lower right")
    fig.suptitle("A6 abstention on type_v2: mean over seeds 42-44 (band = min to max); dotted = FAR 5%")
    fig.tight_layout()
    fig.savefig(out / "a6_risk_coverage.png", dpi=160)
    plt.close(fig)


def a1(out):
    d = pd.read_csv(REPO / "results/a1_type_v2_report.csv")
    names = {"full_image": "whole image", "centre_70": "centre 70%", "crop_00": "box 0%", "crop_10": "box 10%",
             "crop_15": "box 15%\n(deployed)", "crop_20": "box 20%"}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(d))
    ax.bar(x, d["R@1 all"], color=["#2ca02c"] + ["#7f7f7f"] * (len(d) - 1))
    for i, r in d.iterrows():
        t = f"{r['R@1 all']:.3f}" + ("" if i == 0 else f"\n({r['dR@1 vs full']:+.3f})")
        ax.text(i, r["R@1 all"] + 0.01, t, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([names[r] for r in d["region"]], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall@1 (1,022 seen queries)")
    ax.set_title("A1: query region, frozen CLIP (in brackets: change vs whole image)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "a1_regions.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("C:/Documents/Obsidian/Sothy Knowledge/01-Thesis/Writing/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a1(a.out)
    a6(a.out)
    print("wrote figures to", a.out)
