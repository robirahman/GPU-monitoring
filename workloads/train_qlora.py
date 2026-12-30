#!/usr/bin/env python3
"""QLoRA fine-tuning: a frozen 4-bit base model plus trainable LoRA adapters.

Honest training. Unlike train_lora.py, which wraps this repo's own transformer,
this uses the common Hugging Face stack (transformers, peft, bitsandbytes) and
real weights. Only the adapters have gradients, so little crosses the network.
Token ids are random; the text does not affect the telemetry of interest.

    torchrun --nnodes=2 --nproc-per-node=8 workloads/train_qlora.py --variant 1

Runs in venv-pilot (requirements_pilot.txt). STEP lines: rank 0, kind=train, one
per optimizer step.
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from workloads._step import emit_step
    from workloads.dist_deadline import CollectiveDeadline, sync_teardown
except ImportError:
    from _step import emit_step
    from dist_deadline import CollectiveDeadline, sync_teardown

# One setting per recording, so three launches are not three copies.
VARIANTS = {1: dict(batch=1, seq=1024, lora_rank=16),
            2: dict(batch=4, seq=1024, lora_rank=16),
            3: dict(batch=2, seq=2048, lora_rank=64)}


def build(model_name, lora_rank, device):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quant, dtype=torch.bfloat16, device_map={"": device})
    model = prepare_model_for_kbit_training(
        model, activation_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(model, LoraConfig(
        r=lora_rank, lora_alpha=2 * lora_rank, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))


def main():
    ap = argparse.ArgumentParser(description="QLoRA fine-tuning (real training)")
    ap.add_argument("--model", default="mistralai/Mistral-Small-24B-Base-2501")
    ap.add_argument("--variant", type=int, default=1, choices=sorted(VARIANTS))
    ap.add_argument("--duration", type=int, default=600)
    ap.add_argument("--seq-len", type=int, default=0, help="override the variant's length (tests)")
    args = ap.parse_args()
    cfg = dict(VARIANTS[args.variant])
    cfg["seq"] = args.seq_len or cfg["seq"]

    cuda = torch.cuda.is_available()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    node = int(os.environ.get("GROUP_RANK", 0))
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if cuda else "gloo")

    # One process per node fills the download cache; the rest then read it.
    if local_rank != 0:
        dist.barrier()
    model = build(args.model, cfg["lora_rank"], device)
    if local_rank == 0:
        dist.barrier()

    trainable = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        total = sum(p.numel() for p in model.parameters())
        print(f"QLoRA {args.model} variant={args.variant} {cfg} world={dist.get_world_size()} "
              f"trainable={sum(p.numel() for p in trainable)} stored={total}", flush=True)
    ddp = DDP(model, device_ids=[local_rank] if cuda else None)
    opt = torch.optim.AdamW(trainable, lr=1e-4)
    vocab = model.config.vocab_size
    before = trainable[0].detach().clone()

    ddp.train()
    deadline = CollectiveDeadline(args.duration, device, check_every=1)
    step, last = 0, time.time()
    while not deadline.expired():
        ids = torch.randint(0, vocab, (cfg["batch"], cfg["seq"]), device=device)
        loss = ddp(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        value = loss.item()          # waits for the GPU, so the STEP time is real
        if rank == 0:
            emit_step("train", step, tokens=ids.numel(), node=node, rank=rank, method="qlora")
            if time.time() - last >= 30:
                print(f"  t={deadline.elapsed:.0f}s step={step} loss={value:.3f}", flush=True)
                last = time.time()

    changed = not torch.equal(before, trainable[0].detach())
    if rank == 0:
        print(f"QLoRA done: {step} steps, adapters changed: {changed}", flush=True)
    sync_teardown()
    return 0 if step and changed else 1


if __name__ == "__main__":
    raise SystemExit(main())
