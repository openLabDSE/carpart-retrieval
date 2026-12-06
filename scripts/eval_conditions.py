#!/usr/bin/env python3
"""A4 on type_v2: Recall@1 of frozen and fine-tuned CLIP when the QUERY images get simulated garage conditions.

Queries (seen + held-out) are scaled onto a white 512 px canvas, degraded by one of six conditions
(glare, lowlight, clutter, oblique, occlusion, grease; scripts/data/garage_conditions.py, one fixed moderate
severity, deterministic per image), then embedded like any query. The gallery stays clean. Two references:
``original`` (exactly the A5 pipeline, to check the numbers against the A5 note) and ``canvas`` (same canvas,
no degradation: the fair baseline for the drop). Drop = condition minus canvas, paired bootstrap over queries.
SIMULATED: not real garage photographs, evaluation only, never training.

Usage:
    python scripts/eval_conditions.py --out E:/car_search_data/results/a4_conditions
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))
from eval_checkpoint import CLIP_MEAN, CLIP_STD, bootstrap_ci
from garage_conditions import CONDS, FN, fit_canvas
from wise_ft import blend, frozen_state

EVAL = Path(r"E:\car_search_data\eda\type_v2\splits_type_v2_eval.json")
CKPT = Path(r"E:\car_search_data\checkpoints\a5seeds_v2")
REFS = ("original", "canvas")


def ranks(sim: np.ndarray, g_types: np.ndarray, q_types: list) -> np.ndarray:
    """Rank of each query's true type, types ranked by their best gallery image (1 = first)."""
    types = sorted(set(g_types.tolist()))
    best = np.stack([sim[:, g_types == t].max(1) for t in types], 1)
    idx = np.array([types.index(t) for t in q_types])
    truth = best[np.arange(len(q_types)), idx]
    return 1 + (best > truth[:, None]).sum(1)


def paired_ci(a: np.ndarray, b: np.ndarray, resamples=1000, seed=42):
    """Mean of (a - b) with a percentile bootstrap interval over queries."""
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), size=(resamples, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed-tag", default="42", help="training seed of B and C used (checkpoint folder suffix)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N queries per set")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from PIL import Image
    from torchvision import transforms as T
    from transformers import CLIPVisionModelWithProjection

    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    gallery = ev["catalog"]
    sets = {"seen": ev["queries"]["valid"], "heldout": ev["queries"]["heldout"]}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    queries = [(name, q) for name, qs in sets.items() for q in qs]
    print({k: len(v) for k, v in sets.items()}, "gallery", len(gallery), flush=True)

    prep = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.PILToTensor()])
    # Decoded 224 px uint8 images live in on-disk memmaps, not RAM: this machine is limited by virtual memory
    # (paging file) and other jobs run beside this one.
    variants = (*REFS, *CONDS)
    cdir = a.out / "_cache"
    cdir.mkdir(parents=True, exist_ok=True)

    def mm(name: str, n: int):
        return np.lib.format.open_memmap(cdir / f"{name}.npy", mode="w+", dtype=np.uint8, shape=(n, 3, 224, 224))

    gal_paths = [r["image"] for r in gallery]
    gal_mm = mm("gallery", len(gal_paths))
    for i, p in enumerate(gal_paths):
        with Image.open(p) as im:
            gal_mm[i] = prep(im.convert("RGB")).numpy()
    q_mm = {v: mm(f"q_{v}", len(queries)) for v in variants}
    for i, (_, q) in enumerate(queries):
        p = q["image"]
        with Image.open(p) as im:
            im = im.convert("RGB")
            q_mm["original"][i] = prep(im).numpy()
            canvas = fit_canvas(im)
        q_mm["canvas"][i] = prep(canvas).numpy()
        for c in CONDS:
            q_mm[c][i] = prep(FN[c](canvas, random.Random(f"{p}|{c}|1"))).numpy()
        if i % 100 == 0:
            print(f"prepared {i}/{len(queries)}", flush=True)
    for m in (gal_mm, *q_mm.values()):
        m.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPVisionModelWithProjection.from_pretrained(a.model).to(dev).eval()
    proj = torch.nn.Linear(768, 768, bias=False).to(dev)
    frozen = {g: {k: v.to(dev) for k, v in sd.items()} for g, sd in frozen_state(model).items()}
    mean = torch.tensor(CLIP_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=dev).view(1, 3, 1, 1)

    def load_state(state):
        with torch.no_grad():
            model.vision_model.load_state_dict({k: v.to(dev) for k, v in state["vision_model"].items()})
            model.visual_projection.load_state_dict({k: v.to(dev) for k, v in state["visual_projection"].items()})
            proj.load_state_dict({k: v.to(dev) for k, v in state["proj"].items()})

    def embed(arr) -> np.ndarray:
        out = []
        for i in range(0, len(arr), a.batch):
            x = (torch.from_numpy(np.ascontiguousarray(arr[i:i + a.batch])).to(dev).float() / 255 - mean) / std
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                f = model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
                out.append(torch.nn.functional.normalize(proj(f.float()).float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    g_types = np.array([r["part_id"] for r in gallery])
    # (arm label, tuned run or None, alpha): the tuned checkpoint is loaded once and dropped, to keep memory low
    plan = [("A frozen", None, None), ("B (a=1)", "B", 1.0), ("D blend(A,B) a=0.5", "B", 0.5),
            ("C (a=1)", "C", 1.0), ("E blend(A,C) a=0.5", "C", 0.5)]
    results, per_query = {}, []
    loaded, ckpt = None, None
    for arm, run, alpha in plan:
        if run != loaded:
            ckpt = None if run is None else torch.load(CKPT / f"{run}_s{a.seed_tag}" / "model.pt", map_location="cpu", weights_only=True)
            loaded = run
        load_state(frozen if ckpt is None else (ckpt if alpha == 1.0 else blend(frozen, ckpt, alpha)))
        G = embed(gal_mm)
        res = {}
        for v in variants:
            Q = embed(q_mm[v])
            sim = Q @ G.T
            for sname in sets:
                sel = [i for i, (n, _) in enumerate(queries) if n == sname]
                rk = ranks(sim[sel], g_types, [queries[i][1]["part_id"] for i in sel])
                res[(sname, v)] = (rk == 1).astype(float)
                for i, r in zip(sel, rk):
                    per_query.append({"arm": arm, "set": sname, "variant": v, "image": queries[i][1]["image"],
                                      "src": queries[i][1].get("src"), "rank": int(r)})
        results[arm] = res
        print(arm, {s: {v: round(float(res[(s, v)].mean()), 3) for v in variants} for s in sets}, flush=True)

    summary = []
    for arm, res in results.items():
        for sname in sets:
            base = res[(sname, "canvas")]
            for v in variants:
                h = res[(sname, v)]
                lo, hi = bootstrap_ci(h)
                row = {"arm": arm, "set": sname, "variant": v, "n": len(h), "recall@1": round(float(h.mean()), 4),
                       "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
                if v not in REFS:
                    d, dl, dh = paired_ci(h, base)
                    row.update(drop_vs_canvas=round(d, 4), drop_ci_low=round(dl, 4), drop_ci_high=round(dh, 4))
                summary.append(row)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(a.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in summary for k in r}))
        w.writeheader()
        w.writerows(summary)
    with open(a.out / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_query[0]))
        w.writeheader()
        w.writerows(per_query)
    (a.out / "run_info.json").write_text(json.dumps({"seed_tag": a.seed_tag, "condition_seed": 1, "canvas": 512,
                                                      "queries": {k: len(v) for k, v in sets.items()}}, indent=2))
    del gal_mm, q_mm
    shutil.rmtree(cdir, ignore_errors=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
