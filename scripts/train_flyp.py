#!/usr/bin/env python3
"""FLYP (Goyal et al., 2023, arXiv:2212.00638): fine-tune CLIP with its own contrastive loss on image and caption pairs.

Differences from train_embedding.py: both the image and the text encoder are trained, the loss is CLIP's symmetric
image-text cross-entropy with the learned logit scale, there is no projection head (the saved 768x768 projection is the
identity, so eval_a5.py, eval_a6.py and wise_ft.py read the checkpoint unchanged), and batches are random images, not
P x K, so several images of one type share a caption in a batch ("class collisions" are left in, as in the paper).
Caption: "a photo of a {type}", seen types only; the tuning-train split holds no held-out type.

Memory (8 GB GPU): the text embeddings and the lowest 6 of 12 text layers are frozen (the full text tower peaked at 8.75 GB, over the 8 GB card);
the image encoder is fully trained.
Batch 64 through gradient caching (micro-batches of 16), not the protocol's 256 or more: stated deviation.

Usage:
    python scripts/train_flyp.py --config configs/a5/a5_type_v2.yaml --seed 42 --out E:/car_search_data/checkpoints/flyp_v2/F_s42
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

from train_embedding import CLIP_MEAN, CLIP_STD, REPO, parts_from_manifest

TEMPLATE = "a photo of a {}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True, help="YAML whose train.split names the training manifest")
    ap.add_argument("--split", type=Path)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=250)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--freeze-text-layers", type=int, default=6, help="lowest N of the 12 text layers stay frozen (memory)")
    ap.add_argument("--micro", type=int, default=16, help="micro-batch for gradient caching (memory only; the loss is over --batch)")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import yaml
    split = a.split or Path(yaml.safe_load(a.config.read_text(encoding="utf-8"))["train"]["split"])

    import torch
    from PIL import Image
    from torchvision import transforms as T
    from transformers import CLIPModel, CLIPTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    parts = parts_from_manifest(json.loads(split.read_text(encoding="utf-8")))
    items = [(img, pid) for pid, imgs in parts.items() for img in imgs]
    steps_epoch = math.ceil(len(items) / a.batch)
    total = a.epochs * steps_epoch
    if a.max_steps:
        total = min(total, a.max_steps)

    dev = "cuda"
    model = CLIPModel.from_pretrained(a.model).to(dev)
    model.gradient_checkpointing_enable()
    tok = CLIPTokenizer.from_pretrained(a.model)
    # memory: freeze the text embeddings and the lower text layers (the full text tower overflowed 8 GB: 8.75 GB peak)
    for q in model.text_model.embeddings.parameters():
        q.requires_grad_(False)
    for layer in model.text_model.encoder.layers[:a.freeze_text_layers]:
        for q in layer.parameters():
            q.requires_grad_(False)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.1, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total - a.warmup))))
    tf = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0), ratio=(0.9, 1.1), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
    caps = {pid: tok([TEMPLATE.format(pid)], padding="max_length", max_length=16, truncation=True, return_tensors="pt")["input_ids"][0]
            for pid in parts}

    model.train()
    log, step, t_start = [], 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    rng = random.Random(a.seed)
    while step < total:
        order = list(range(len(items)))
        rng.shuffle(order)
        for i in range(0, len(order) - a.batch + 1, a.batch):
            if step >= total:
                break
            t0 = time.time()
            batch = [items[j] for j in order[i:i + a.batch]]
            x = torch.stack([tf(Image.open(REPO / p if not Path(p).is_absolute() else p).convert("RGB")) for p, _ in batch]).to(dev)
            ids = torch.stack([caps[pid] for _, pid in batch]).to(dev)
            # gradient caching (Gao et al. 2021): embed the whole batch without gradients in micro-batches, take the loss
            # gradient w.r.t. the embeddings, then re-run each micro-batch with gradients. Same loss as one batch of 64.
            def embed_chunk(sl):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ie = model.get_image_features(pixel_values=x[sl])
                    te = model.get_text_features(input_ids=ids[sl])
                return ie.float(), te.float()
            chunks = [slice(c, c + a.micro) for c in range(0, len(batch), a.micro)]
            with torch.no_grad():
                cache = [embed_chunk(sl) for sl in chunks]
            ie = torch.cat([c[0] for c in cache]).requires_grad_(True)
            te = torch.cat([c[1] for c in cache]).requires_grad_(True)
            scale = model.logit_scale.exp().clamp(max=100)
            li = scale * torch.nn.functional.normalize(ie, dim=-1) @ torch.nn.functional.normalize(te, dim=-1).T
            tgt = torch.arange(len(batch), device=dev)
            loss = (torch.nn.functional.cross_entropy(li, tgt) + torch.nn.functional.cross_entropy(li.T, tgt)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for sl in chunks:
                ci, ct = embed_chunk(sl)
                torch.autograd.backward([ci, ct], [ie.grad[sl], te.grad[sl]])
            torch.nn.utils.clip_grad_norm_(params, a.clip_grad)
            opt.step()
            sched.step()
            torch.cuda.synchronize()
            step += 1
            log.append({"step": step, "loss": round(loss.item(), 4), "scale": round(scale.item(), 2), "sec": round(time.time() - t0, 2)})
            print(f"step{step}/{total} loss {loss.item():.4f} scale {scale.item():.1f} {log[-1]['sec']}s", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"proj": {"weight": torch.eye(768)}, "vision_model": model.vision_model.state_dict(),
                "visual_projection": model.visual_projection.state_dict()}, a.out / "model.pt")
    torch.save({"text_model": model.text_model.state_dict(), "text_projection": model.text_projection.state_dict()}, a.out / "text_tower.pt")
    summary = {"args": {k: str(v) for k, v in vars(a).items()} | {"split": str(split)}, "train_images": len(items), "types": len(parts),
               "batch": a.batch, "steps": step, "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "total_sec": round(time.time() - t_start, 1), "log": log}
    (a.out / "train_log.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"done: {step} steps, peak {summary['peak_gpu_gb']} GB, {summary['total_sec']} s -> {a.out}")


if __name__ == "__main__":
    main()
