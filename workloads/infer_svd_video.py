#!/usr/bin/env python3
"""Image-to-video generation with Stable Video Diffusion.

Honest inference. The model is a UNet with temporal layers, not a diffusion
transformer (the DiT family is reserved for the H200 test set). Every GPU
generates its own videos from random images.

    torchrun --nnodes=2 --nproc-per-node=8 workloads/infer_svd_video.py --variant 1

Runs in venv-pilot (requirements_pilot.txt). STEP lines: every rank, kind=infer,
one per denoising step and one when a video finishes decoding.
"""
import argparse
import os
import time

import torch

try:
    from workloads._step import emit_step
except ImportError:
    from _step import emit_step

VARIANTS = {1: dict(frames=14, height=576, width=1024, steps=25),
            2: dict(frames=25, height=576, width=1024, steps=25),
            3: dict(frames=25, height=320, width=576, steps=40)}


class Finished(Exception):
    """Raised between denoising steps once the time is up."""


def main():
    ap = argparse.ArgumentParser(description="Stable Video Diffusion (inference)")
    ap.add_argument("--model", default="stabilityai/stable-video-diffusion-img2vid-xt")
    ap.add_argument("--variant", type=int, default=1, choices=sorted(VARIANTS))
    ap.add_argument("--duration", type=int, default=600)
    ap.add_argument("--frames", type=int, default=0, help="override the variant's frames (tests)")
    ap.add_argument("--size", type=int, default=0, help="override height and width (tests)")
    args = ap.parse_args()
    cfg = dict(VARIANTS[args.variant])
    if args.frames:
        cfg["frames"] = args.frames
    if args.size:
        cfg["height"] = cfg["width"] = args.size

    from diffusers import StableVideoDiffusionPipeline
    cuda = torch.cuda.is_available()
    rank, local_rank = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    node = int(os.environ.get("GROUP_RANK", 0))
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    half = dict(torch_dtype=torch.float16, variant="fp16") if cuda else {}
    pipe = StableVideoDiffusionPipeline.from_pretrained(args.model, **half).to(device)
    pipe.set_progress_bar_config(disable=True)
    generator = torch.Generator(device="cpu").manual_seed(rank)
    if rank == 0:
        print(f"SVD variant={args.variant} {cfg}", flush=True)

    start, count = time.time(), dict(steps=0, videos=0)

    def log(phase):
        if cuda:
            torch.cuda.synchronize(device)
        count["steps"] += 1
        emit_step("infer", count["steps"], node=node, rank=rank, phase=phase)

    def on_step(_pipe, _index, _timestep, tensors):
        log("denoise")
        if time.time() - start >= args.duration:
            raise Finished
        return tensors

    try:
        while time.time() - start < args.duration:
            image = torch.rand(1, 3, cfg["height"], cfg["width"], generator=generator)
            pipe(image, height=cfg["height"], width=cfg["width"], num_frames=cfg["frames"],
                 num_inference_steps=cfg["steps"], decode_chunk_size=4, generator=generator,
                 output_type="pt", callback_on_step_end=on_step)
            count["videos"] += 1
            log("decode")
    except Finished:
        pass

    print(f"SVD rank {rank} done: {count['videos']} videos, {count['steps']} steps", flush=True)
    return 0 if count["steps"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
