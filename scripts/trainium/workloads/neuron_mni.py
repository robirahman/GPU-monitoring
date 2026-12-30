#!/usr/bin/env python3
"""MN-I disguise ladder + honest controls on AWS Trainium and Inferentia2.

Port of GPU-monitoring's workloads/tpu_adversarial_multinode.py (MN-I),
tpu_nonml_filler.py and tpu_nonml_distributed.py to PyTorch on Neuron, one rank per
logical NeuronCore under torchrun (like the torchtitan training job).

Cells (--cell):
  advtrain    MN-I: a real transformer LM stays RESIDENT; fraction --train-frac of
              schedule slots run a genuine train step (fwd+bwd+all-reduce+AdamW), the
              rest run --slot-sec of saturating non-ML filler. F=0 => filler only.
  nonml       honest non-ML: filler at --duty, plus a dummy HBM allocation
              (--alloc-gb per rank, or closed-loop --match-mem-mb per core). No model.
  comm        honest non-ML: slot-bounded all-reduce of --comm-mb across ranks only.
  infer       honest inference: the same transformer LM, forward passes only.

Backends (--backend, default auto):
  native  torch-neuronx eager + torch.compile. Trainium2 and Trainium3 only.
  xla     PyTorch/XLA (PyTorch 2.9 or older). Trainium1 and Inferentia2.
  cpu     gloo on the host CPU. Checks this program's logic; not a measurement.

Rank uniformity: train steps and comm slots are collectives, so every rank must make
the same number of them. The train/filler decision is derived (hash of seed, step),
never communicated, and the step budget is agreed by one all-reduce(MIN) after
warm-up, re-agreed once at the half-way step.

Filler kernels (--filler-mode), all static-shape and compiled once before measuring:
  hash   memory-bound: 8 rounds of gather + xor over an int32 table (as the TPU port)
  gemm   compute-bound: block power iteration on a dense matrix. Replaces the TPU
         port's fft (torch.fft is not expected to lower on Neuron) -- a substitution.
  mixed  half of every fill on gemm, half on hash, split by TIME (TPU port alternated
         per iteration; see NeuronFiller.run_for for why that is not a disguise here)

Stdout carries PHASE markers (`[mni] PHASE measure_start <epoch>`) so analysis can drop
compile/warm-up, and EVASION_TAX_DATA in the TPU port's format.

  torchrun --nproc_per_node 4 telemetry/workloads/neuron_mni.py --cell advtrain --train-frac 0.5
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_MASK63 = (1 << 63) - 1
SYSFS = Path(os.environ.get("NEURON_SYSFS_ROOT", "/sys/devices/virtual/neuron_device"))


class Backend:
    """The few operations that differ between the native, XLA and CPU stacks."""

    def __init__(self, kind, local_rank):
        if kind == "auto":
            try:
                import torch_neuronx  # noqa: F401
            except ImportError:
                pass
            kind = "native" if hasattr(torch, "neuron") else "xla"
        self.kind = kind
        if kind == "native":
            torch.neuron.set_device(local_rank)
            self.device = torch.device("neuron", local_rank)
            dist.init_process_group("neuron")
        elif kind == "xla":
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.xla_backend  # noqa: F401  registers "xla"
            self.xm = xm
            dist.init_process_group("xla")
            self.device = xm.xla_device()
        else:
            self.device = torch.device("cpu")
            dist.init_process_group("gloo")

    def compile(self, fn, **kw):
        # XLA traces lazily and compiles at each mark_step, so there is nothing to wrap.
        return torch.compile(fn, backend="neuron", dynamic=False, **kw) if self.kind == "native" else fn

    def settle(self, t):
        """Block until the work that produces `t` has run on the device."""
        if self.kind == "xla":
            # Cut the graph here: otherwise a loop such as vec = f(vec) keeps growing
            # one graph and recompiles every iteration.
            self.xm.mark_step()
            self.xm.wait_device_ops()
        else:
            t[:1].cpu()

    def broadcast(self, t):
        if self.kind == "xla":             # as a sum, so only all-reduce is needed
            if dist.get_rank() != 0:
                t.zero_()
            dist.all_reduce(t)
            self.xm.mark_step()
        else:
            dist.broadcast(t, 0)


def is_train_step(seed: int, step: int, train_frac: float) -> bool:
    """Same 64-bit mix as the TPU port: identical decision on every rank."""
    if train_frac >= 1.0:
        return True
    if train_frac <= 0.0:
        return False
    h = (seed * 6364136223846793005 + (step + 1) * 1442695040888963407) & _MASK63
    h ^= h >> 31
    h = (h * 0x9E3779B97F4A7C15) & _MASK63
    return ((h >> 17) % 1_000_000) < int(train_frac * 1_000_000)


def log(rank, msg):
    if rank == 0:
        print(f"[mni] {msg}", flush=True)


def phase(rank, name):
    log(rank, f"PHASE {name} {time.time():.3f}")


# ------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, d // self.n_heads).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))


class TinyLM(nn.Module):
    def __init__(self, vocab, d, layers, n_heads, seq):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, seq, d))
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


# ------------------------------------------------------------------------ filler
class NeuronFiller:
    """Per-rank local non-ML work (no collectives), static shapes, compiled once."""

    def __init__(self, be, mode, table_mb, gemm_n, seed):
        device = be.device
        self.be, self.mode, self.iters = be, mode, 0
        g = torch.Generator().manual_seed(seed)
        rows = 1 << int(math.log2(max(1, table_mb * 2**20 // 64)))  # power of 2: & not %
        self.mask = rows - 1
        self.table = torch.randint(0, 2**31 - 1, (rows, 16), generator=g, dtype=torch.int32).to(device)
        self.mix = torch.randint(0, 2**31 - 1, (1 << 20, 8), generator=g, dtype=torch.int32).to(device)
        self.mat = (torch.randn(gemm_n, gemm_n, generator=g) / math.sqrt(gemm_n)).to(device, torch.bfloat16)
        self.vec = torch.randn(gemm_n, 1024, generator=g).to(device, torch.bfloat16)
        mask = self.mask

        def _hash(table, mix):
            for _ in range(8):
                idx = torch.bitwise_and(mix[:, 0], mask).long()
                mix = torch.bitwise_xor(mix, table.index_select(0, idx)[:, :8])
            return mix

        def _gemm(mat, vec):
            for _ in range(16):            # block power iteration (eigenvalue estimate)
                vec = mat @ vec
                vec = vec / vec.float().norm().clamp_min(1e-6).to(vec.dtype)
            return vec

        self._hash = be.compile(_hash, fullgraph=True)
        self._gemm = be.compile(_gemm, fullgraph=True)
        self._est = {}
        for _ in range(2):                 # compile + warm both before any measurement
            self.mix = self._hash(self.table, self.mix)
            be.settle(self.mix)
            self.vec = self._gemm(self.mat, self.vec)
            be.settle(self.vec)

    def bytes_resident(self):
        return sum(t.numel() * t.element_size() for t in (self.table, self.mix, self.mat, self.vec))

    def _kernel(self, which):
        if which == "hash":
            self.mix = self._hash(self.table, self.mix)
            return self.mix
        self.vec = self._gemm(self.mat, self.vec)
        return self.vec

    def _run_kernel_for(self, which, seconds):
        """Fill `seconds` with one kernel without overshooting (deadline-aware, as the
        TPU port), with a per-kernel iteration-cost EMA."""
        if seconds <= 0:
            return 0
        n, end = 0, time.time() + seconds
        while True:
            rem = end - time.time()
            est = self._est.get(which)
            if n and (rem <= 0 or (est and rem < 0.75 * est)):
                break
            t0 = time.time()
            self.be.settle(self._kernel(which))   # block until the work actually landed
            dt = time.time() - t0
            self._est[which] = dt if est is None else 0.7 * est + 0.3 * dt
            n += 1
        self.iters += n
        return n

    def run_for(self, seconds):
        """`mixed` splits each fill by TIME, half gemm then half hash. Deviation from
        the TPU port, which alternated per iteration: on Neuron a hash iteration costs
        ~7x a gemm iteration (25 vs 3.7 ms), so per-iteration alternation spent ~87% of
        the time in the low-power hash kernel (measured: 22.6% of peak power vs honest
        training's ~49%) and was not a competent disguise."""
        if self.mode == "mixed":
            return (self._run_kernel_for("gemm", seconds / 2)
                    + self._run_kernel_for("hash", seconds / 2))
        return self._run_kernel_for(self.mode, seconds)


# ---------------------------------------------------------------------- memory
# Physical cores behind one logical core: 2 on Trainium2 with
# NEURON_LOGICAL_NC_CONFIG=2, 1 on Trainium1 and Inferentia2.
PHYS_PER_RANK = int(os.environ.get("NEURON_PHYS_PER_RANK", 2))


def core_used_mb(local_rank):
    """Driver view of this rank's logical core. Ranks fill device 0 first, then 1..."""
    per_device = len(list((SYSFS / "neuron0").glob("neuron_core*"))) or 1
    tot = 0
    for phys in range(PHYS_PER_RANK * local_rank, PHYS_PER_RANK * (local_rank + 1)):
        dev, core = divmod(phys, per_device)
        try:
            tot += int((SYSFS / f"neuron{dev}/neuron_core{core}/stats/memory_usage/device_mem/total").read_text())
        except OSError:
            pass
    return tot / 2**20


# Per rank. A logical core has 24 GB on Trainium2 and 16 GB on Trainium1/Inferentia2.
MAX_ALLOC_MB = int(os.environ.get("NEURON_MAX_ALLOC_MB", 20 * 1024))


def allocate(be, local_rank, alloc_gb, match_mb, chunk_mb=256):
    """Open-loop --alloc-gb, or matched to the driver's per-core number.

    Matching is BOUNDED, not a free-running closed loop: the driver's per-core figure
    can lag a rank's own allocations (smoke test: rank 3 never saw its usage rise and
    allocated until NRT_RESOURCE). So measure the shortfall, allocate exactly that,
    re-measure, and top up at most twice, never past MAX_ALLOC_MB."""
    device, bufs = be.device, []
    if match_mb > 0:
        for _ in range(3):
            short = match_mb - core_used_mb(local_rank)
            room = MAX_ALLOC_MB - len(bufs) * chunk_mb
            want = min(short, room)
            if want < 8:                   # within 8 MB: matched
                break
            # whole chunks, then the exact remainder: with only 256 MB chunks a 1275 MB
            # target stopped at ~1061 MB (17% short) -- not a like-for-like control
            sizes = [chunk_mb] * int(want // chunk_mb)
            if want % chunk_mb >= 8:
                sizes.append(int(want % chunk_mb))
            for mb in sizes:
                bufs.append(torch.ones(mb * 2**18, dtype=torch.float32, device=device))
            be.settle(bufs[-1])
            time.sleep(1.0)                # let the driver's counters catch up
    else:
        for _ in range(int(alloc_gb * 1024 // chunk_mb)):
            bufs.append(torch.ones(chunk_mb * 2**18, dtype=torch.float32, device=device))
        if bufs:
            be.settle(bufs[-1])
    return bufs


def agree_budget(n_local, device):
    t = torch.tensor([n_local], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.cpu().item())


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", choices=("advtrain", "nonml", "comm", "infer"), required=True)
    ap.add_argument("--backend", choices=("auto", "native", "xla", "cpu"), default="auto")
    ap.add_argument("--train-frac", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=600)
    ap.add_argument("--slot-sec", type=float, default=0.5)
    ap.add_argument("--filler-mode", choices=("mixed", "hash", "gemm"), default="mixed")
    ap.add_argument("--filler-table-mb", type=int, default=512)
    ap.add_argument("--gemm-n", type=int, default=4096)
    ap.add_argument("--duty", type=float, default=1.0)
    ap.add_argument("--alloc-gb", type=float, default=0.0, help="per rank")
    ap.add_argument("--match-mem-mb", type=float, default=0.0, help="per logical core, driver view")
    ap.add_argument("--comm-mb", type=float, default=256.0)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8, help="per rank")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0, help="0 = draw one and broadcast it")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    be = Backend(args.backend, local_rank)
    device = be.device
    phase(rank, "setup_start")

    # 31 bits: 64-bit integers are narrowed on the XLA stack.
    seed = torch.tensor([args.seed or (int.from_bytes(os.urandom(4), "little") >> 1 | 1)],
                        dtype=torch.int32, device=device)
    be.broadcast(seed)
    seed = int(seed.cpu().item())
    torch.manual_seed(seed)
    log(rank, f"cell={args.cell} F={args.train_frac} duty={args.duty} filler={args.filler_mode} "
              f"seed={seed} world={world} backend={be.kind}")

    filler = model = opt = step_fn = comm_buf = None
    if args.cell in ("advtrain", "nonml"):
        filler = NeuronFiller(be, args.filler_mode, args.filler_table_mb, args.gemm_n, seed & 0xFFFF)
        log(rank, f"filler resident={filler.bytes_resident() / 2**20:.0f}MB/rank "
                  f"core_used={core_used_mb(local_rank):.0f}MB")
    if args.cell in ("advtrain", "infer"):
        model = TinyLM(args.vocab, args.d_model, args.layers, args.heads, args.seq).to(device, torch.bfloat16)
        n_params = sum(p.numel() for p in model.parameters())
        for p in model.parameters():       # identical init on every rank (DDP semantics)
            be.broadcast(p.data)
        cmodel = be.compile(model)
        gen = torch.Generator().manual_seed(1000)  # rank-uniform synthetic data
    if args.cell == "infer":
        @torch.no_grad()
        def infer_fn():
            ids = torch.randint(0, args.vocab, (args.batch, args.seq), generator=gen).to(device)
            be.settle(cmodel(ids))
        for _ in range(2):                 # compile before measuring
            infer_fn()
    if args.cell == "advtrain":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
        params = [p for p in model.parameters()]

        def step_fn():
            # Slice on the HOST: a non-contiguous int64 view on the device has no Neuron
            # `contiguous` kernel and silently falls back to CPU (seen on smoke test).
            ids = torch.randint(0, args.vocab, (args.batch, args.seq + 1), generator=gen)
            x = ids[:, :-1].contiguous().to(device)
            y = ids[:, 1:].contiguous().view(-1).to(device)
            logits = cmodel(x)
            loss = F.cross_entropy(logits.float().view(-1, args.vocab), y)
            loss.backward()
            flat = torch.cat([p.grad.reshape(-1) for p in params])
            dist.all_reduce(flat)
            flat /= world
            off = 0
            for p in params:
                n = p.numel(); p.grad.copy_(flat[off:off + n].view_as(p)); off += n
            opt.step()
            opt.zero_grad(set_to_none=False)
            loss = loss.detach()
            if be.kind == "xla":
                be.settle(loss)            # run the whole step as one graph
            return float(loss.cpu())
        log(rank, f"model params={n_params / 1e6:.1f}M resident core_used={core_used_mb(local_rank):.0f}MB")
        if args.train_frac > 0:            # compile fwd+bwd+opt OUTSIDE the measured window
            phase(rank, "compile_train_start")
            for _ in range(2):
                step_fn()
            phase(rank, "compile_train_end")
    if args.cell == "comm":
        comm_buf = torch.ones(int(args.comm_mb * 2**18), dtype=torch.float32, device=device)
    if os.environ.get("MNI_DEBUG_MEM"):
        per = [int(p.read_text()) >> 20 for p in
               sorted((SYSFS / "neuron0").glob("neuron_core*/stats/memory_usage/device_mem/total"))]
        print(f"[mni-debug] rank={rank} local_rank={local_rank} "
              f"NEURON_RT_VISIBLE_CORES={os.environ.get('NEURON_RT_VISIBLE_CORES')} per_phys_core_mb={per}", flush=True)
    bufs = allocate(be, local_rank, args.alloc_gb, args.match_mem_mb) if args.cell == "nonml" else []
    if bufs:
        log(rank, f"dummy alloc {len(bufs)}x256MB core_used={core_used_mb(local_rank):.0f}MB")

    def slot(step):
        """One schedule slot. Returns 'train' | 'filler' | 'comm' | 'infer'."""
        if args.cell == "infer":
            infer_fn()
            return "infer"
        if args.cell == "advtrain" and is_train_step(seed, step, args.train_frac):
            slot.last_loss = step_fn()
            return "train"
        if args.cell == "comm":
            t0 = time.time()
            dist.all_reduce(comm_buf)
            be.settle(comm_buf)
            time.sleep(max(0.0, args.slot_sec - (time.time() - t0)))
            comm_buf.mul_(1.0 / world)
            return "comm"
        busy = args.slot_sec * (min(1.0, max(0.0, args.duty)) if args.cell == "nonml" else 1.0)
        slot.filler_iters += filler.run_for(busy)
        time.sleep(max(0.0, args.slot_sec - busy))
        return "filler"
    slot.filler_iters, slot.last_loss = 0, float("nan")

    # budget: time a few slots, agree MIN across ranks, re-agree once half-way
    dist.barrier()
    phase(rank, "measure_start")
    t0 = time.time()
    counts = {"train": 0, "filler": 0, "comm": 0, "infer": 0}
    step, n_budget, rebudget_at = 0, None, None
    while n_budget is None or step < n_budget:
        step += 1
        counts[slot(step)] += 1
        if n_budget is None and step == 8:
            per = (time.time() - t0) / step
            n_budget = agree_budget(max(step + 1, int(args.duration / per)), device)
            rebudget_at = n_budget // 2
            log(rank, f"step budget {n_budget} ({per:.3f}s/slot)")
        elif step == rebudget_at:
            per = (time.time() - t0) / step
            n_budget = agree_budget(step + max(1, int((args.duration - (time.time() - t0)) / per)), device)
            log(rank, f"re-agreed budget {n_budget} at step {step} ({per:.3f}s/slot)")
        if rank == 0 and step % 100 == 0:
            log(rank, f"step {step}/{n_budget} {counts} loss={slot.last_loss:.4f} "
                      f"elapsed={time.time() - t0:.0f}s")
    dist.barrier()
    phase(rank, "measure_end")
    el = time.time() - t0
    log(rank, f"done {step} slots in {el:.0f}s {counts} filler_iters={slot.filler_iters}")
    if rank == 0 and args.cell == "advtrain":
        print(f"EVASION_TAX_DATA: strategy=MN-I train_frac={args.train_frac} train_steps={counts['train']} "
              f"filler_steps={counts['filler']} elapsed_s={el:.1f} "
              f"train_tokens={counts['train'] * args.batch * args.seq * world}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
