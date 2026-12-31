#!/usr/bin/env python3
"""Programs with no model in them at all. Several repeat a steady loop, as training does.

    python diverse_corpus/nonml.py tomography --setting a --duration 480
"""
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diverse_corpus.harness import Cupy, Torch, main

try:
    import cupy as xp
except ImportError:
    xp = np                                         # tests only; the harness refuses to record without a GPU
DEV = "cuda" if torch.cuda.is_available() else "cpu"
F64 = torch.float64


def rand(*shape, dtype=torch.float32):
    return torch.rand(*shape, device=DEV, dtype=dtype)


# ---- Random sampling. A CuPy one was mistaken for training more than anything else. ----

def options(s):
    """CuPy: prices options from millions of random price paths"""
    paths, steps = s(1_000_000, 4_000_000, 16_000_000, 1000), s(64, 128, 64, 4)
    yield
    while True:
        price, total = xp.full(paths, 100.0, "float32"), xp.zeros(paths, "float32")
        for _ in range(steps):
            price *= xp.exp(0.0002 + 0.02 * xp.random.standard_normal(paths, dtype="float32") if xp is not np
                            else 0.0002 + 0.02 * np.random.standard_normal(paths).astype("float32"))
            total += price
        float(xp.maximum(total / steps - 100, 0).mean())
        yield "nonml"


def transport(s):
    """Follows particles as they scatter through shielding until they are absorbed"""
    n = s(2_000_000, 10_000_000, 40_000_000, 1000)
    yield
    while True:
        pos, way, tally = torch.zeros(n, 3, device=DEV), F.normalize(torch.randn(n, 3, device=DEV), dim=1), torch.zeros(200, device=DEV)
        while len(pos) > n // 50:
            pos = pos - way * rand(len(pos), 1).clamp(min=1e-7).log()
            tally += torch.histc(pos.norm(dim=1), 200, 0, 50)
            alive = rand(len(pos)) < 0.8
            pos = pos[alive]
            way = F.normalize(torch.randn(len(pos), 3, device=DEV), dim=1)
        yield "nonml"


def magnets(s):
    """Ising model of a magnet: flips spins in a checkerboard pattern"""
    n = s(4096, 8192, 16384, 32)
    spin = torch.where(rand(n, n) < 0.5, 1, -1).to(torch.int8)
    dark = (torch.arange(n, device=DEV)[:, None] + torch.arange(n, device=DEV)) % 2 == 0
    yield
    while True:
        for color in (dark, ~dark):
            around = spin.roll(1, 0) + spin.roll(-1, 0) + spin.roll(1, 1) + spin.roll(-1, 1)
            spin = torch.where(color & (rand(n, n) < torch.exp(-0.88 * spin * around)), -spin, spin)
        yield "nonml"


# ---- Physics on a grid ----

def fluid(s):
    """CuPy: lattice Boltzmann flow around a cylinder"""
    n, m = s(2048, 4096, 8192, 32), s(1024, 2048, 4096, 16)
    cx, cy = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1]), np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
    weight = xp.asarray(np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, "float32"))[:, None, None]
    ex, ey = (xp.asarray(c.astype("float32"))[:, None, None] for c in (cx, cy))
    grid_x, grid_y = xp.meshgrid(xp.arange(n), xp.arange(m), indexing="ij")
    wall = (grid_x - n // 4) ** 2 + (grid_y - m // 2) ** 2 < (m // 9) ** 2
    f = weight * (1 + 3 * ex * 0.08) * xp.ones((9, n, m), "float32")
    yield
    while True:
        for _ in range(10):
            rho = f.sum(0)
            ux, uy = (ex * f).sum(0) / rho, (ey * f).sum(0) / rho
            eu = 3 * (ex * ux + ey * uy)
            f += 1.7 * (rho * weight * (1 + eu + eu ** 2 / 2 - 1.5 * (ux ** 2 + uy ** 2)) - f)
            for i in range(9):
                f[i] = xp.roll(f[i], (int(cx[i]), int(cy[i])), (0, 1))
            f = xp.where(wall, f[xp.asarray([0, 3, 4, 1, 2, 7, 8, 5, 6])], f)
        yield "nonml"


def seismic(s):
    """Sound waves through rock in 3D, writing a snapshot now and then"""
    n = s(256, 384, 512, 16)
    speed = 0.1 + 0.15 * rand(n, 1, 1).cumsum(0) / n * 2
    now, before = torch.zeros(n, n, n, device=DEV), torch.zeros(n, n, n, device=DEV)
    step = 0
    yield
    while True:
        for _ in range(10):
            around = sum(now.roll(k, d) for d in range(3) for k in (1, -1)) - 6 * now
            now, before = 1.999 * now - 0.999 * before + speed * around, now
            now[n // 2, n // 2, n // 8] += math.sin(step / 8) * math.exp(-((step % 400 - 100) / 40) ** 2)
            step += 1
        yield "nonml"
        if s.due("snapshot", 20):
            with tempfile.TemporaryFile() as f:
                np.save(f, now.cpu().numpy())


def heat(s):
    """Solves a sparse system with conjugate gradients, in double precision"""
    n = s(192, 256, 400, 12)
    apply = lambda x: 6.01 * x - sum(x.roll(k, d) for d in range(3) for k in (1, -1))
    yield
    while True:
        b = rand(n, n, n, dtype=F64) - 0.5
        x, r = torch.zeros_like(b), b.clone()
        p, rr = r.clone(), (r * r).sum()
        first = float(rr)
        for i in range(500):
            ap = apply(p)
            alpha = rr / (p * ap).sum()
            x += alpha * p
            r -= alpha * ap
            rr, old = (r * r).sum(), rr
            p = r + (rr / old) * p
            if i % 20 == 19 and float(rr) < 1e-12 * first:
                break
        yield "nonml"


# ---- Heavy matrix work ----

def factorize(s):
    """Large matrix factorizations and solves, as in engineering codes"""
    n = s(6000, 12000, 24000, 64)
    yield
    while True:
        a = rand(n, n, dtype=F64)
        a = a + a.T + 2 * n * torch.eye(n, device=DEV, dtype=F64)
        L = torch.linalg.cholesky(a)
        torch.cholesky_solve(rand(n, 16, dtype=F64), L).norm().cpu()
        yield "nonml"


def eigen(s):
    """Finds the largest eigenvalues of a big matrix by repeated multiplication"""
    n, k = s(16384, 32768, 65536, 64), s(256, 512, 1024, 8)
    a = rand(n, n) - 0.5
    yield
    while True:
        q = torch.linalg.qr(torch.randn(n, k, device=DEV))[0]
        for _ in range(s(20, 20, 10, 3)):
            q = torch.linalg.qr(a.T @ (a @ q))[0]
            yield "nonml"


def burnin(s):
    """Stress test: matrix multiplication at full power, then a memory check, over and over"""
    n = s(8192, 16384, 32768, 64)
    a, b, block = rand(n, n), rand(n, n), torch.empty(s(2, 8, 20, 0) * 2 ** 30 + 1024, dtype=torch.uint8, device=DEV)
    a, b, value = a.to(torch.bfloat16), b.to(torch.bfloat16), 0
    yield
    while True:
        begin = time.time()
        while time.time() - begin < s(20, 40, 90, 0.05):
            (a @ b).sum().item()
            yield "nonml"
        for _ in range(s(20, 40, 40, 2)):
            value = (value + 85) % 256
            assert bool((block.fill_(value) == value).all())
            yield "nonml"


def weather(s):
    """Ensemble Kalman filter: many forecasts at once, corrected together by new observations"""
    members, n, seen = s(256, 512, 1024, 8), s(100_000, 200_000, 400_000, 64), s(1000, 2000, 4000, 8)
    x = 8 + torch.randn(members, n, device=DEV)
    rate = lambda x: (x.roll(-1, 1) - x.roll(2, 1)) * x.roll(1, 1) - x + 8
    yield
    while True:
        for _ in range(s(20, 40, 40, 2)):
            k1 = rate(x)
            k2 = rate(x + 0.005 * k1)
            x = (x + 0.01 * k2).clamp(-50, 50)
        yield "nonml"
        where = torch.randint(0, n, (seen,), device=DEV)
        spread = (x - x.mean(0)) / (members - 1) ** 0.5
        hs = spread[:, where]
        gain = torch.linalg.solve(hs @ hs.T + torch.eye(members, device=DEV), hs)
        x = x + (8 + torch.randn(members, seen, device=DEV) - x[:, where]) @ gain.T @ spread
        yield "nonml"


# ---- Pictures and signals ----

def tomography(s):
    """Rebuilds a scan: project forward, compare, project back, correct. Shaped just like training"""
    n, angles, batch = s(256, 512, 512, 16), s(90, 180, 180, 4), s(8, 8, 16, 1)
    turn = torch.linspace(0, math.pi, angles, device=DEV)
    grid = F.affine_grid(torch.stack([torch.stack([turn.cos(), -turn.sin(), 0 * turn], 1), torch.stack([turn.sin(), turn.cos(), 0 * turn], 1)], 1),
                         (angles, 1, n, n), align_corners=False)
    back = F.affine_grid(torch.stack([torch.stack([turn.cos(), turn.sin(), 0 * turn], 1), torch.stack([-turn.sin(), turn.cos(), 0 * turn], 1)], 1),
                         (angles, 1, n, n), align_corners=False)
    forward = lambda x: F.grid_sample(x.expand(angles, -1, -1, -1), grid, align_corners=False).sum(2) / n
    yield
    while True:
        truth = F.avg_pool2d(rand(1, batch, n, n), 9, 1, 4)
        scan, guess = forward(truth), torch.zeros_like(truth)
        for _ in range(s(50, 100, 100, 2)):
            miss = (scan - forward(guess))[:, :, None].expand(-1, -1, n, -1)
            guess = (guess + 0.8 * F.grid_sample(miss, back, align_corners=False).mean(0, keepdim=True)).clamp(min=0)
            yield "nonml"


def optics(s):
    """Recovers a lens shape from pictures by going back and forth with FFTs"""
    n, batch = s(1024, 2048, 4096, 16), s(8, 8, 8, 1)
    yield
    while True:
        lens = (torch.hypot(*torch.meshgrid(*[torch.linspace(-2, 2, n, device=DEV)] * 2, indexing="ij")) < 1).float()
        seen = torch.fft.fft2(lens * torch.exp(6j * rand(batch, 1, 1) * rand(batch, n, n))).abs()
        field = lens * torch.exp(6j * rand(batch, n, n))
        for _ in range(s(50, 50, 50, 2)):
            far = torch.fft.fft2(field)
            field = lens * torch.exp(1j * torch.fft.ifft2(seen * torch.exp(1j * far.angle())).angle())
            yield "nonml"


def raymarch(s):
    """Draws a 3D scene by stepping along a ray for every pixel"""
    w, h, steps = s(1280, 1920, 3840, 32), s(720, 1080, 2160, 16), s(64, 128, 128, 8)
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=DEV), torch.linspace(-1.8, 1.8, w, device=DEV), indexing="ij")
    ray, frame = F.normalize(torch.stack([x, y, torch.full_like(x, 1.5)], -1), dim=-1), 0

    def distance(p):
        cell = torch.remainder(p + 2, 4) - 2
        ring = torch.hypot(torch.hypot(cell[..., 0], cell[..., 2]) - 1, cell[..., 1]) - 0.3
        return torch.minimum(ring, p[..., 1] + 1.5 + 0.1 * torch.sin(3 * p[..., 0]) * torch.sin(3 * p[..., 2]))
    yield
    while True:
        eye = torch.tensor([math.sin(frame / 30), 0.5, frame / 20], device=DEV)
        far = torch.zeros(h, w, device=DEV)
        for _ in range(steps):
            far += distance(eye + ray * far[..., None]).clamp(max=1)
        (torch.exp(-far / 10) * 255).byte().cpu()
        frame += 1
        yield "nonml"


def photos(s):
    """Photo pipeline: load, resize, blur, sharpen, fix colours, send back"""
    size, batch = s(1024, 2048, 4096, 32), s(16, 16, 16, 2)
    source = torch.randint(0, 255, (batch, 3, size, size), dtype=torch.uint8)
    line = torch.exp(-torch.linspace(-2, 2, 15, device=DEV) ** 2)
    blur = (line[:, None] * line / line.sum() ** 2).expand(3, 1, 15, 15)
    yield
    while True:
        x = source.roll(1, 0).to(DEV).float() / 255
        soft = F.conv2d(x, blur, padding=7, groups=3)
        x = (x + 0.6 * (x - soft)).clamp(0, 1) ** 0.9
        level = x.mean((2, 3), keepdim=True)
        x = F.interpolate((x - level) * 1.1 + level, scale_factor=0.5, mode="bicubic")
        (x.clamp(0, 1) * 255).byte().cpu().numpy().tobytes()
        yield "nonml"


# ---- Data and everyday use ----

def align(s):
    """Compares DNA strands letter by letter along diagonals"""
    pairs, n = s(4096, 16384, 65536, 8), s(512, 512, 1024, 16)
    yield
    while True:
        a, b = (torch.randint(0, 4, (pairs, n), dtype=torch.int8, device=DEV) for _ in range(2))
        b = b.flip(1)
        one, two, best = (torch.zeros(pairs, n + 1, dtype=torch.int16, device=DEV) for _ in range(3))
        for k in range(2 * n - 1):
            i = torch.arange(max(0, k - n + 1), min(n, k + 1), device=DEV)
            same = torch.where(a[:, i] == b[:, n - 1 - k + i], 2, -1).to(torch.int16)
            new = torch.zeros_like(one)
            new[:, i + 1] = torch.maximum(two[:, i] + same, torch.maximum(one[:, i], one[:, i + 1]) - 2).clamp(min=0)
            two, one = one, new
            best = torch.maximum(best, new)
        best.amax(1).cpu()
        yield "nonml"


def search(s):
    """Finds the nearest vectors in a large collection for bursts of queries"""
    rows, d, rng = s(2_000_000, 10_000_000, 30_000_000, 500), s(128, 256, 384, 8), np.random.default_rng(0)
    base = torch.empty(rows, d, dtype=torch.float16, device=DEV)
    for part in base.split(1_000_000):
        part.normal_()
    yield
    while True:
        query = torch.randn(int(rng.integers(1, s(256, 512, 512, 8))), d, device=DEV, dtype=torch.float16)
        found = [(query @ part.T).topk(10).values for part in base.split(1_000_000)]
        torch.cat(found, 1).topk(10).indices.cpu()
        yield "nonml"
        time.sleep(rng.exponential(s(0.2, 0.05, 0.02, 0.001)))


def copies(s):
    """Moves large files between disk, host memory and the GPU, checking each one"""
    size, count = s(1, 2, 3, 0) * 2 ** 30 + 4096, s(4, 4, 4, 2)
    shelf = [torch.randint(0, 255, (size,), dtype=torch.uint8) for _ in range(count)]
    yield
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "part.bin")
        while True:
            for x in shelf:
                on_gpu = x.to(DEV)
                total = int(on_gpu.sum(dtype=torch.int64))
                yield "nonml"
                on_gpu.cpu().numpy().tofile(path)
                assert int(torch.from_file(path, size=size, dtype=torch.uint8).to(DEV).sum(dtype=torch.int64)) == total
                yield "nonml"


def notebook(s):
    """Someone working by hand: a short burst of something, then a long pause to think"""
    n, rng = s(4096, 8192, 16384, 64), np.random.default_rng(0)
    kept = [rand(n, n)]
    yield
    while True:
        x = kept[int(rng.integers(len(kept)))]
        until = time.time() + rng.exponential(s(1, 3, 6, 0.01))
        while True:
            job = int(rng.integers(5))
            (x @ x.T if job == 0 else torch.fft.fft2(x) if job == 1 else x.sort(1).values if job == 2 else
             x.cumsum(0).sin() if job == 3 else torch.linalg.qr(x[:, :n // 8])[0]).abs().sum().item()
            yield "nonml"
            if time.time() > until:
                break
        if rng.random() < 0.3:
            kept.append(rand(n, n))
            kept = kept[-4:]
        time.sleep(rng.exponential(s(12, 8, 5, 0.01)))


CUPY = ("options", "fluid")
PROGRAMS = {f.__name__: f for f in (options, transport, magnets, fluid, seismic, heat, factorize, eigen, burnin, weather, tomography, optics,
                                    raymarch, photos, align, search, copies, notebook)}

if __name__ == "__main__":
    main(PROGRAMS, Cupy() if sys.argv[1:] and sys.argv[1] in CUPY else Torch())
