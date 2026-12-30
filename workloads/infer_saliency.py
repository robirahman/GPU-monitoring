#!/usr/bin/env python3
"""Saliency maps (SmoothGrad): backward passes with no weight updates.

NOT training, and a deliberate near miss. Every pass runs forward and
backward like training does, but the gradient is taken with respect to the
input pixels and the weights never change. A detector that really recognizes
"backward pass" will flag this. Every GPU works alone, as in a batch
explanation job. Images are random noise.

    torchrun --nnodes=2 --nproc-per-node=8 workloads/infer_saliency.py --variant 1

Runs in venv-pilot (requirements_pilot.txt). STEP lines: every rank, kind=infer
(the label rule is whether weights are updated), one per batch.
"""
import argparse
import os
import time

import torch

try:
    from workloads._step import emit_step
except ImportError:
    from _step import emit_step

VARIANTS = {1: dict(model="google/vit-large-patch16-224", batch=32),
            2: dict(model="facebook/convnextv2-large-22k-224", batch=32),
            3: dict(model="google/vit-large-patch16-224", batch=128)}
NOISY_COPIES = 8


def fingerprint(model):
    return sum(float(p.detach().double().sum()) for p in model.parameters())


def main():
    ap = argparse.ArgumentParser(description="SmoothGrad saliency maps (inference)")
    ap.add_argument("--variant", type=int, default=1, choices=sorted(VARIANTS))
    ap.add_argument("--duration", type=int, default=600)
    ap.add_argument("--model", default="", help="override the variant's model (tests)")
    ap.add_argument("--batch-size", type=int, default=0, help="override the variant's batch (tests)")
    args = ap.parse_args()
    cfg = dict(VARIANTS[args.variant])
    cfg.update(model=args.model or cfg["model"], batch=args.batch_size or cfg["batch"])

    from transformers import AutoModelForImageClassification
    cuda = torch.cuda.is_available()
    rank, local_rank = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    node = int(os.environ.get("GROUP_RANK", 0))
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    torch.manual_seed(rank)
    model = AutoModelForImageClassification.from_pretrained(
        cfg["model"], dtype=torch.bfloat16 if cuda else torch.float32).to(device).eval()
    model.requires_grad_(False)          # only the pixels receive gradients
    before = fingerprint(model)
    size = model.config.image_size
    dtype = next(model.parameters()).dtype
    if rank == 0:
        print(f"saliency variant={args.variant} {cfg} image={size}", flush=True)

    start, step = time.time(), 0
    while time.time() - start < args.duration:
        images = torch.randn(cfg["batch"], 3, size, size, device=device, dtype=dtype)
        saliency = torch.zeros_like(images)
        for _ in range(NOISY_COPIES):
            noisy = (images + 0.15 * torch.randn_like(images)).requires_grad_(True)
            top = model(pixel_values=noisy).logits.max(dim=-1).values.sum()
            saliency += torch.autograd.grad(top, noisy)[0].abs()
        step += 1
        float(saliency[0, 0, 0, 0])      # waits for the GPU, so the STEP time is real
        emit_step("infer", step, passes=2 * NOISY_COPIES, node=node, rank=rank,
                  method="smoothgrad")

    unchanged = fingerprint(model) == before
    print(f"saliency rank {rank} done: {step} batches, weights unchanged: {unchanged}", flush=True)
    return 0 if step and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
