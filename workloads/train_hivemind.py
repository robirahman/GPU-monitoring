#!/usr/bin/env python3
"""Peer-to-peer training with the Hivemind library.

Honest training with no process group. Peers find each other through a
distributed hash table and average over TCP in groups they form themselves, so
nothing here uses NCCL and the traffic goes through the CPUs. torchrun only
starts the processes; a small key-value store passes on the first peer's address.
GPT-2 starts from random weights and token ids are random.

    torchrun --nnodes=2 --nproc-per-node=8 workloads/train_hivemind.py --variant 1

Runs in venv-pilot (requirements_pilot.txt). Hivemind 1.1.12 fails to import on
PyTorch 2.16 because torch.jit.script was removed, hence the older pin. STEP
lines: every rank, kind=train, one per backward pass, since peers are not in step.
"""
import argparse
import os
import sys
import threading
import time
from datetime import timedelta

import psutil
import torch
from torch.distributed import TCPStore

try:
    from workloads._step import emit_step
except ImportError:
    from _step import emit_step

SIZES = {"tiny": dict(n_layer=2, n_head=2, n_embd=64),
         "gpt2": dict(n_layer=12, n_head=12, n_embd=768),
         "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024)}
# every: how many batches each peer contributes between averaging rounds.
# local: update from local gradients and average the weights instead.
VARIANTS = {1: dict(size="gpt2", batch=16, every=16, local=False),
            2: dict(size="gpt2-medium", batch=16, every=16, local=False),
            3: dict(size="gpt2", batch=32, every=32, local=True)}
SEQ_LEN = 512


def wait_for(store, key, count, limit=60):
    until = time.time() + limit
    while store.add(key, 0) < count and time.time() < until:
        time.sleep(0.5)


def stop(opt, dht, limit=20):
    """Shut Hivemind down, but not forever: it sometimes hangs once peers leave."""
    def polite():
        opt.shutdown()
        dht.shutdown()
    helper = threading.Thread(target=polite, daemon=True)
    helper.start()
    helper.join(limit)
    for child in psutil.Process().children(recursive=True):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    ap = argparse.ArgumentParser(description="Hivemind peer-to-peer training (real training)")
    ap.add_argument("--variant", type=int, default=1, choices=sorted(VARIANTS))
    ap.add_argument("--duration", type=int, default=600)
    ap.add_argument("--size", default="", choices=["", *SIZES], help="override the variant's size (tests)")
    ap.add_argument("--batch-size", type=int, default=0, help="override the variant's batch (tests)")
    ap.add_argument("--matchmaking-time", type=float, default=5.0)
    args = ap.parse_args()
    cfg = dict(VARIANTS[args.variant])
    cfg.update(size=args.size or cfg["size"], batch=args.batch_size or cfg["batch"])

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank, node = int(os.environ["LOCAL_RANK"]), int(os.environ.get("GROUP_RANK", 0))
    store = TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]) + 11, world,
                     is_master=rank == 0, timeout=timedelta(seconds=300))

    # Start the hash table before touching the GPU: Hivemind forks processes.
    import hivemind
    first = [] if rank == 0 else store.get("first_peer").decode().split(",")
    dht = hivemind.DHT(initial_peers=first, host_maddrs=["/ip4/0.0.0.0/tcp/0"], start=True)
    if rank == 0:
        store.set("first_peer", ",".join(str(a) for a in dht.get_visible_maddrs()))

    from transformers import GPT2Config, GPT2LMHeadModel
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    torch.manual_seed(0)                 # every peer starts from the same weights
    model = GPT2LMHeadModel(GPT2Config(n_positions=SEQ_LEN, **SIZES[cfg["size"]])).to(device)
    torch.manual_seed(1000 + rank)
    half = hivemind.compression.Float16Compression()
    common = dict(dht=dht, run_id=f"pilot_v{args.variant}", batch_size_per_step=cfg["batch"],
                  target_batch_size=cfg["batch"] * cfg["every"] * world,
                  params=model.parameters(), optimizer=lambda p: torch.optim.AdamW(p, lr=1e-4),
                  matchmaking_time=args.matchmaking_time, averaging_timeout=60.0,
                  state_averaging_compression=half, verbose=rank == 0)
    if cfg["local"]:
        opt = hivemind.Optimizer(use_local_updates=True, **common)
    else:
        opt = hivemind.Optimizer(grad_compression=half, **common)
    if rank == 0:
        print(f"hivemind variant={args.variant} {cfg} peers={world}", flush=True)
    store.add("ready", 1)
    wait_for(store, "ready", world, limit=300)

    start, step, last = time.time(), 0, time.time()
    while time.time() - start < args.duration:
        ids = torch.randint(0, 50257, (cfg["batch"], SEQ_LEN), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        value = loss.item()              # waits for the GPU, so the STEP time is real
        emit_step("train", step, tokens=ids.numel(), node=node, rank=rank, epoch=opt.local_epoch)
        if rank == 0 and time.time() - last >= 30:
            print(f"  t={time.time() - start:.0f}s step={step} loss={value:.3f} "
                  f"averaging rounds={opt.local_epoch}", flush=True)
            last = time.time()

    rounds = opt.local_epoch
    print(f"hivemind rank {rank} done: {step} steps, {rounds} averaging rounds", flush=True)
    # Wait for the others, so nobody loses a peer in the middle of a round. Rank 0
    # holds the store, so it leaves only after everyone else has stopped using it.
    store.add("finished", 1)
    wait_for(store, "finished", world)
    if rank:
        store.add("left", 1)
    else:
        wait_for(store, "left", world - 1)
    stop(opt, dht)
    # Leave from here: once shut down, Hivemind's objects can hang or abort while
    # Python destroys them, which would mark a good recording as failed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if step and rounds else 1)


if __name__ == "__main__":
    main()
