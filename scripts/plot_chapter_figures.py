#!/usr/bin/env python3
"""Chapter 3 and 4 figures: 3.1 example images per source, 3.2 images per type and role, 4.1 system overview, 4.2 crop rule.

Usage: python scripts/plot_chapter_figures.py [--out DIR]   (needs the E: alias: subst E: D:\\)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

EDA = Path(r"E:\car_search_data\eda\type_v2")
# one example per source; the Commons image is public domain (Harrikkamies, Wikimedia Commons, File:Engine oil filter cutaway.JPG)
EXAMPLES = [
    ("Kaggle web photo (alternator)", r"C:\Users\HP Omen 16\.vscode\car_search\data\raw\roboflow\car parts 50\train\ALTERNATOR\016.jpg"),
    ("HITL crop from a car photo (bumper)", r"E:\car_search_data\car_part_retrieval_data\final_dataset\images\hitl\bumper\hitl_Car_damages_1147_1164159368.jpg"),
    ("Wikimedia Commons (oil filter, public domain)", r"E:\car_search_data\raw\commons\images\d3fd95c4c358f6d4.jpg"),
    ("Synthetic render (spark plug)", r"E:\car_search_data\car_part_retrieval_data\final_dataset\images\synthetic\spark_plug\synth_049df1e6_closeup_A.jpg"),
]


def fig31(out):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (cap, p) in zip(axs, EXAMPLES):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(cap, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig3_1_examples.png", dpi=160)
    plt.close(fig)


def fig32(out):
    tr = json.loads((EDA / "splits_type_v2_train.json").read_text(encoding="utf-8"))
    ev = json.loads((EDA / "splits_type_v2_eval.json").read_text(encoding="utf-8"))
    held = set(tr["heldout_part_ids"])
    roles = {"train": Counter(r["part_id"] for r in tr["catalog"]), "gallery": Counter(r["part_id"] for r in ev["catalog"]),
             "seen queries": Counter(r["part_id"] for r in ev["queries"]["valid"]),
             "held-out queries": Counter(r["part_id"] for r in ev["queries"]["heldout"])}
    types = sorted({t for c in roles.values() for t in c}, key=lambda t: -sum(c[t] for c in roles.values()))
    fig, ax = plt.subplots(figsize=(9, 12))
    left = [0] * len(types)
    colours = {"train": "#7f7f7f", "gallery": "#1f77b4", "seen queries": "#2ca02c", "held-out queries": "#d62728"}
    for role, c in roles.items():
        vals = [c[t] for t in types]
        ax.barh(range(len(types)), vals, left=left, color=colours[role], label=role)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels([t + (" *" if t in held else "") for t in types], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("images (type_v2)")
    ax.set_title("Images per part type and role (* = held-out type, never in training)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_2_images_per_type.png", dpi=160)
    plt.close(fig)
    return {k: sum(v.values()) for k, v in roles.items()}, len(types)


def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#33507a", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def arrow(ax, a, b, label=None, side="r"):
    ax_, ay, aw, ah = a
    bx, by, bw, bh = b
    if side == "r":
        p, q = (ax_ + aw, ay + ah / 2), (bx, by + bh / 2)
    elif side == "d":
        p, q = (ax_ + aw / 2, ay), (bx + bw / 2, by + bh)
    else:
        p, q = (ax_ + aw / 2, ay + ah), (bx + bw / 2, by)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333333"))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, label, ha="center", fontsize=7.5, color="#444444")


def fig41(out):
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    photo = box(ax, 0.1, 2.3, 1.3, 1.0, "Query photo", fc="#fff6e0", ec="#9a6b00")
    prep = box(ax, 1.9, 2.3, 1.7, 1.0, "Validation and\npreprocessing\n(4.2)")
    yolo = box(ax, 4.1, 3.9, 1.7, 1.0, "Part detector\nYOLOv8 (4.3)")
    crop = box(ax, 6.3, 3.9, 1.7, 1.0, "Crop rule\nbox or whole\nimage (4.3)")
    clip = box(ax, 8.5, 3.9, 1.7, 1.0, "CLIP ViT-L/14\nimage vector (4.4)")
    iidx = box(ax, 10.7, 3.9, 1.9, 1.0, "Image index\nQdrant (4.6)")
    ocr = box(ax, 4.1, 0.7, 1.7, 1.0, "OCR\nPaddleOCR (4.5)")
    txt = box(ax, 6.3, 0.7, 1.7, 1.0, "Brand, part\nnumber, text\nvector (4.5)")
    tidx = box(ax, 8.5, 0.7, 1.7, 1.0, "Text index and\ncatalogue query\n(4.6, 4.5)")
    merge = box(ax, 10.7, 2.3, 1.9, 1.0, "Merge and\nwarnings (4.7)", fc="#e9f6ec", ec="#2d6a3e")
    res = box(ax, 10.7, 0.1, 1.9, 0.9, "Ranked products\n+ message (4.8)", fc="#fff6e0", ec="#9a6b00")
    arrow(ax, photo, prep)
    arrow(ax, prep, yolo)
    arrow(ax, yolo, crop)
    arrow(ax, crop, clip)
    arrow(ax, clip, iidx)
    arrow(ax, prep, ocr)
    arrow(ax, ocr, txt)
    arrow(ax, txt, tidx)
    arrow(ax, iidx, merge, side="d")
    arrow(ax, tidx, merge, side="r")
    arrow(ax, merge, res, side="d")
    ax.annotate("part type (confidence >= 0.4)\nfilters the catalogue query only", xy=(8.5 + 0.85, 1.7), xytext=(5.6, 2.55), fontsize=7.5,
                arrowprops=dict(arrowstyle="-|>", color="#a33", lw=1), color="#a33")
    ax.text(0.1, 5.35, "Figure 4.1. System overview (section numbers in brackets). CLIP receives the unfiltered view; detector and OCR receive the filtered image.", fontsize=9)
    fig.savefig(out / "fig4_1_system_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig42(out):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    inp = box(ax, 0.1, 1.8, 1.9, 1.0, "Preprocessed image\n(640 x 640)", fc="#fff6e0", ec="#9a6b00")
    det = box(ax, 2.6, 1.8, 1.9, 1.0, "YOLOv8 detector")
    yes = box(ax, 5.2, 3.2, 3.0, 1.0, "Box found\nconfidence >= 0.5, area >= 2%\nkeep the best box")
    no = box(ax, 5.2, 0.4, 3.0, 1.0, "No box")
    sq = box(ax, 8.6, 3.2, 2.2, 1.0, "Square crop,\n15% padding,\nblack at the border", fc="#e9f6ec", ec="#2d6a3e")
    wh = box(ax, 8.6, 0.4, 2.2, 1.0, "Whole image\n(the service rule)", fc="#e9f6ec", ec="#2d6a3e")
    arrow(ax, inp, det)
    arrow(ax, det, yes)
    ax.add_patch(FancyArrowPatch((4.5, 2.3), (5.2, 0.9), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333333"))
    arrow(ax, yes, sq)
    arrow(ax, no, wh)
    clip = box(ax, 11.4, 1.8, 1.9, 1.0, "CLIP image\nembedding (4.4)")
    for src in (sq, wh):
        ax.add_patch(FancyArrowPatch((src[0] + src[2], src[1] + src[3] / 2), (clip[0], clip[1] + clip[3] / 2), arrowstyle="-|>",
                                     mutation_scale=12, lw=1.2, color="#333333"))
    ax.text(0.1, 4.35, "Figure 4.2. Query region rule. The detected part type goes to the catalogue metadata query only, and only at confidence >= 0.4.", fontsize=9)
    fig.savefig(out / "fig4_2_crop_rule.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("C:/Documents/Obsidian/Sothy Knowledge/01-Thesis/Writing/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig31(a.out)
    print("fig 3.2 totals", fig32(a.out))
    fig41(a.out)
    fig42(a.out)
    print("wrote", a.out)
