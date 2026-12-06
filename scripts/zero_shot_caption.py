#!/usr/bin/env python3
"""Text-aware baseline for FLYP: frozen CLIP zero-shot, caption "a photo of a {type}" (same caption as train_flyp.py).

Each query image is assigned the type whose caption embedding is closest. Label set = all 60 type_v2 types
(held-out types are in the label set, as they are in the gallery for A5). No training.
Usage: python scripts/zero_shot_caption.py --out DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

EVAL = Path(r"E:\car_search_data\eda\type_v2\splits_type_v2_eval.json")
TRAIN = Path(r"E:\car_search_data\eda\type_v2\splits_type_v2_train.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--template", default="a photo of a {}")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    held = set(json.loads(TRAIN.read_text(encoding="utf-8"))["heldout_part_ids"])
    types = sorted({r["part_id"] for r in ev["catalog"]})
    model = CLIPModel.from_pretrained(a.model).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(a.model)

    def feats_text(texts):
        x = proc(text=texts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            return torch.nn.functional.normalize(model.get_text_features(**x), dim=-1)

    def feats_img(paths):
        out = []
        for i in range(0, len(paths), 32):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
            x = proc(images=ims, return_tensors="pt").to(dev)
            with torch.no_grad():
                out.append(torch.nn.functional.normalize(model.get_image_features(**x), dim=-1).cpu())
        return torch.cat(out)

    T = feats_text([a.template.format(t) for t in types]).cpu()
    res = {"template": a.template, "n_types": len(types), "heldout_types": sorted(held)}
    seen_idx = [i for i, t in enumerate(types) if t not in held]
    for name, rows in (("seen", ev["queries"]["valid"]), ("heldout", ev["queries"]["heldout"])):
        I = feats_img([r["image"] for r in rows])
        S = (I @ T.T).numpy()
        gold = np.array([types.index(r["part_id"]) for r in rows])
        ok = (S.argmax(1) == gold).astype(float)
        res[f"{name}_n"] = len(rows)
        res[f"{name}_R@1_60types"] = round(float(ok.mean()), 4)
        if name == "seen":  # label set limited to the 55 seen types, for comparison with a closed set
            S55 = S[:, seen_idx]
            res["seen_R@1_55types"] = round(float((np.array(seen_idx)[S55.argmax(1)] == gold).mean()), 4)
        rng = np.random.default_rng(0)
        bs = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(2000)]
        res[f"{name}_R@1_ci"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "zero_shot_caption.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
