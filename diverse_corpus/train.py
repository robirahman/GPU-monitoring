#!/usr/bin/env python3
"""Programs that train a model. Data is made up on the spot, so nothing is downloaded.

    python diverse_corpus/train.py gan --setting a --duration 480
"""
import copy
import math
import os
import sys
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diverse_corpus.harness import Torch, main

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rand(*shape):
    return torch.randn(*shape, device=DEV)


def ints(high, *shape):
    return torch.randint(high, shape, device=DEV)


def half(on=True):
    return torch.autocast(DEV, dtype=torch.bfloat16, enabled=on)


def conv(i, o, k=3, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(i, o, k, stride, k // 2, groups=groups, bias=False), nn.GroupNorm(min(8, o), o), nn.SiLU())


def mlp(*sizes):
    layers = [m for i, o in zip(sizes, sizes[1:]) for m in (nn.Linear(i, o), nn.GELU())]
    return nn.Sequential(*layers[:-1])


def update(s, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    s.loss = loss.detach()


# ---- Images and video ----

def gan(s):
    """Generator and discriminator updated in turn"""
    size, width, batch = s(64, 128, 128, 16), s(64, 96, 160, 8), s(256, 128, 256, 4)
    ups, z = int(math.log2(size)) - 2, 128
    G = nn.Sequential(nn.ConvTranspose2d(z, width * 8, 4), nn.BatchNorm2d(width * 8), nn.ReLU(), *[m for i in range(ups) for m in (
        nn.ConvTranspose2d(max(width * 8 >> i, 8), max(width * 4 >> i, 8), 4, 2, 1), nn.BatchNorm2d(max(width * 4 >> i, 8)), nn.ReLU())],
        nn.Conv2d(max(width * 8 >> ups, 8), 3, 3, padding=1), nn.Tanh()).to(DEV)
    D = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), *[m for i in range(ups) for m in (
        nn.LeakyReLU(0.2), nn.Conv2d(width << min(i, 3), width << min(i + 1, 3), 4, 2, 1))],
        nn.LeakyReLU(0.2), nn.Conv2d(width << min(ups, 3), 1, 4)).to(DEV)
    g, d = (torch.optim.Adam(m.parameters(), 2e-4, betas=(0.5, 0.999)) for m in (G, D))
    s.models = [G, D]
    yield
    while True:
        real, fake = torch.tanh(rand(batch, 3, size, size)), G(rand(batch, z, 1, 1))
        update(s, d, F.softplus(-D(real)).mean() + F.softplus(D(fake.detach())).mean())
        update(s, g, F.softplus(-D(fake)).mean())
        yield "train"


def vae(s):
    """Convolutional variational autoencoder"""
    w, size, batch = s(64, 128, 192, 8), s(64, 128, 128, 16), s(256, 128, 256, 4)
    enc = nn.Sequential(conv(3, w, 3, 2), conv(w, 2 * w, 3, 2), conv(2 * w, 4 * w, 3, 2), nn.Conv2d(4 * w, 32, 1)).to(DEV)
    up = lambda i, o: nn.Sequential(nn.Upsample(scale_factor=2), conv(i, o))
    dec = nn.Sequential(conv(16, 4 * w), up(4 * w, 2 * w), up(2 * w, w), up(w, w), nn.Conv2d(w, 3, 1)).to(DEV)
    s.models = [enc, dec]
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-4)
    yield
    while True:
        x = torch.sigmoid(rand(batch, 3, size, size))
        mean, logvar = enc(x).chunk(2, 1)
        logvar = logvar.clamp(-8, 8)
        out = dec(mean + torch.randn_like(mean) * (logvar / 2).exp())
        update(s, opt, F.mse_loss(out, x) - 1e-3 * (1 + logvar - mean ** 2 - logvar.exp()).mean())
        yield "train"


class UNet(nn.Module):
    def __init__(self, w, i, o, depth=4):
        super().__init__()
        ws = [w * 2 ** min(k, 3) for k in range(depth)]
        self.first = conv(i, w)
        self.down = nn.ModuleList(nn.Sequential(conv(a, b, 3, 2), conv(b, b)) for a, b in zip(ws, ws[1:]))
        self.up = nn.ModuleList(nn.Sequential(conv(a + b, a), conv(a, a)) for a, b in zip(ws, ws[1:]))
        self.last = nn.Conv2d(w, o, 1)

    def forward(self, x):
        skips = [self.first(x)]
        for block in self.down:
            skips.append(block(skips[-1]))
        x = skips.pop()
        for block in reversed(self.up):
            skip = skips.pop()
            x = block(torch.cat([F.interpolate(x, size=skip.shape[2:]), skip], 1))
        return self.last(x)


def unet(s):
    """U-Net that labels every pixel of large images, with an evaluation every minute"""
    size, batch = s(256, 512, 768, 32), s(32, 16, 12, 2)
    net = UNet(s(48, 64, 96, 8), 1, 4).to(DEV)
    s.models, opt = [net], torch.optim.AdamW(net.parameters(), 3e-4)
    yield
    while True:
        x = rand(batch, 1, size, size)
        y = (F.avg_pool2d(x, 9, 1, 4)[:, 0] * 6 + 2).long().clamp(0, 3)
        with half(s.name != "a"):
            loss = F.cross_entropy(net(x), y)
        update(s, opt, loss)
        yield "train"
        if s.due("evaluate", 60):
            for _ in range(s(40, 60, 40, 1)):
                with torch.no_grad(), half():
                    net(x).argmax(1).eq(y).float().mean()
                yield "infer"


class Detector(nn.Module):
    """Finds boxes at three scales"""
    def __init__(self, w, classes=80):
        super().__init__()
        self.stem = nn.Sequential(conv(3, w, 3, 2), conv(w, 2 * w, 3, 2), conv(2 * w, 4 * w, 3, 2), conv(4 * w, 4 * w))
        self.c4 = nn.Sequential(conv(4 * w, 8 * w, 3, 2), conv(8 * w, 8 * w))
        self.c5 = nn.Sequential(conv(8 * w, 8 * w, 3, 2), conv(8 * w, 8 * w))
        self.side = nn.ModuleList(nn.Conv2d(c, 4 * w, 1) for c in (4 * w, 8 * w, 8 * w))
        self.head = nn.Sequential(conv(4 * w, 4 * w), conv(4 * w, 4 * w), nn.Conv2d(4 * w, classes + 4, 1))

    def forward(self, x):
        c3 = self.stem(x)
        c4 = self.c4(c3)
        p5 = self.side[2](self.c5(c4))
        p4 = self.side[1](c4) + F.interpolate(p5, scale_factor=2)
        p3 = self.side[0](c3) + F.interpolate(p4, scale_factor=2)
        return torch.cat([self.head(p).flatten(2) for p in (p3, p4, p5)], 2)


def detector(s):
    """Object detector with box and class losses at three scales"""
    net, size, batch = Detector(s(32, 48, 64, 4)).to(DEV), s(416, 640, 800, 32), s(32, 24, 32, 2)
    s.models, opt = [net], torch.optim.SGD(net.parameters(), 1e-3, momentum=0.9, nesterov=True)
    yield
    while True:
        x = rand(batch, 3, size, size)
        with half():
            out = net(x).float()
        hit = torch.rand(batch, out.shape[2], device=DEV) < 0.01
        scores, boxes = out[:, :80], out[:, 80:]
        target = hit[:, None] * F.one_hot(ints(80, batch, out.shape[2]), 80).movedim(2, 1)
        focal = F.binary_cross_entropy_with_logits(scores, target.float(), reduction="none") * (scores.sigmoid() - target).abs() ** 2
        update(s, opt, focal.sum(1).mean() + (hit[:, None] * boxes.abs()).mean())
        yield "train"


def video(s):
    """3D convolutions over short video clips"""
    w, batch, frames, size = s(32, 48, 64, 4), s(24, 16, 24, 2), s(16, 16, 32, 8), s(112, 160, 160, 16)
    block = lambda i, o, st: nn.Sequential(nn.Conv3d(i, o, 3, st, 1, bias=False), nn.BatchNorm3d(o), nn.ReLU())
    net = nn.Sequential(block(3, w, (1, 2, 2)), block(w, 2 * w, 2), block(2 * w, 4 * w, 2), block(4 * w, 8 * w, (1, 2, 2)),
                        nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(8 * w, 400)).to(DEV)
    s.models, opt = [net], torch.optim.SGD(net.parameters(), 0.01, momentum=0.9)
    yield
    while True:
        with half(s.name == "c"):
            loss = F.cross_entropy(net(rand(batch, 3, frames, size, size)), ints(400, batch))
        update(s, opt, loss)
        yield "train"


def superres(s):
    """Image enlarging network that keeps full resolution throughout"""
    w, size, batch = s(64, 96, 128, 8), s(96, 128, 192, 16), s(32, 24, 24, 2)
    net = nn.Sequential(nn.Conv2d(3, w, 3, padding=1), *[nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.ReLU()) for _ in range(s(16, 24, 32, 2))],
                        nn.Conv2d(w, 48, 3, padding=1), nn.PixelShuffle(4)).to(DEV)
    s.models, opt = [net], torch.optim.Adam(net.parameters(), 1e-4)
    yield
    while True:
        big = F.interpolate(rand(batch, 3, size // 4, size // 4), size=4 * size, mode="bicubic")
        update(s, opt, F.l1_loss(net(F.avg_pool2d(big, 4)), big))
        yield "train"


class Block(nn.Module):
    """One attention block, looking at everything or only backwards"""
    def __init__(self, d, heads, causal=False):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out, self.ff = nn.Linear(d, 3 * d), nn.Linear(d, d), mlp(d, 4 * d, d)

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=self.causal).transpose(1, 2).flatten(2))
        return x + self.ff(self.n2(x))


def mae(s):
    """Masked autoencoder: hide three quarters of an image and rebuild it"""
    d, layers, batch, n = s(384, 768, 1024, 32), s(12, 12, 24, 2), s(256, 192, 256, 4), s(196, 196, 256, 16)
    enc = nn.Sequential(nn.Linear(768, d), *[Block(d, d // 32 if d > 32 else 2) for _ in range(layers)]).to(DEV)
    dec = nn.Sequential(nn.Linear(d, 256), *[Block(256, 8) for _ in range(s(4, 8, 8, 1))], nn.Linear(256, 768)).to(DEV)
    place = nn.Parameter(torch.randn(1, n, 768, device=DEV) * 0.02)
    s.models = [enc, dec]
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters(), place], 1.5e-4, fused=DEV == "cuda")
    yield
    while True:
        x, keep = rand(batch, n, 768), n // 4
        order = torch.rand(batch, n, device=DEV).argsort(1)
        with half():
            seen = enc(torch.gather(x + place, 1, order[:, :keep, None].expand(-1, -1, 768)))
            full = torch.cat([seen, seen.new_zeros(batch, n - keep, d)], 1)
            loss = F.mse_loss(dec(torch.gather(full, 1, order.argsort(1)[..., None].expand(-1, -1, d))).float(), x)
        update(s, opt, loss)
        yield "train"


def byol(s):
    """Two distorted views of each image, with a slowly copied teacher network"""
    w, size, batch = s(48, 64, 96, 8), s(96, 128, 160, 16), s(128, 128, 192, 4)
    net = nn.Sequential(conv(3, w, 7, 2), conv(w, 2 * w, 3, 2), conv(2 * w, 4 * w, 3, 2), conv(4 * w, 8 * w, 3, 2), nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(), mlp(8 * w, 2048, 256)).to(DEV)
    teacher, guess = copy.deepcopy(net).requires_grad_(False), mlp(256, 1024, 256).to(DEV)
    s.models, opt = [net, guess], torch.optim.AdamW([*net.parameters(), *guess.parameters()], 3e-4)
    yield
    while True:
        x = rand(batch, 3, size, size)
        views = [torch.roll(x.flip(3) if k else x, 5 * k, 2) * (0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=DEV)) for k in range(2)]
        with torch.no_grad():
            targets = [teacher(v) for v in views]
        update(s, opt, -sum(F.cosine_similarity(guess(net(v)), t).mean() for v, t in zip(views, targets[::-1])))
        with torch.no_grad():
            for t, p in zip(teacher.parameters(), net.parameters()):
                t.lerp_(p, 0.01)
        yield "train"


def distill(s):
    """A small network learns to copy a large frozen one"""
    big, size, batch = s(96, 128, 192, 8), s(128, 192, 224, 16), s(128, 96, 128, 4)
    make = lambda w: nn.Sequential(conv(3, w, 3, 2), conv(w, 2 * w, 3, 2), conv(2 * w, 4 * w, 3, 2), *[conv(4 * w, 4 * w) for _ in range(6)],
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, 1000)).to(DEV)
    teacher, net = make(big).requires_grad_(False), make(max(big // 6, 4))
    s.models, opt = [net], torch.optim.SGD(net.parameters(), 0.05, momentum=0.9)
    yield
    while True:
        x = rand(batch, 3, size, size)
        with torch.no_grad(), half():
            y = teacher(x).float().softmax(1)
        update(s, opt, F.cross_entropy(net(x), y))
        yield "train"


def diskfed(s):
    """Images read from disk and unpacked by the CPU, so the GPU often waits"""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    size, batch, w = s(128, 192, 224, 16), s(128, 128, 256, 4), s(64, 96, 128, 8)
    folder = tempfile.TemporaryDirectory()
    rng = np.random.default_rng(0)
    for i in range(s(256, 256, 512, 8)):
        picture = np.repeat(rng.integers(0, 255, (3, size, size // 4), "uint8"), 4, 2)
        with open(f"{folder.name}/{i}.z", "wb") as f:
            f.write(zlib.compress(picture.tobytes(), 6))
    names = os.listdir(folder.name)

    def read(name):
        with open(f"{folder.name}/{name}", "rb") as f:
            x = np.frombuffer(zlib.decompress(f.read()), "uint8").reshape(3, size, size).astype("float32") / 255
        return x[:, :, ::-1].copy() if rng.random() < 0.5 else x
    net = nn.Sequential(nn.Conv2d(3, w, 4, 4), *[nn.Sequential(nn.Conv2d(w, w, 7, padding=3, groups=w), nn.GroupNorm(1, w), nn.Conv2d(w, 4 * w, 1),
                        nn.GELU(), nn.Conv2d(4 * w, w, 1)) for _ in range(s(6, 9, 12, 2))], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w, 100)).to(DEV)
    s.models, opt = [net], torch.optim.AdamW(net.parameters(), 1e-3)
    readers = ThreadPoolExecutor(s(4, 8, 2, 2))
    yield
    while True:
        x = torch.from_numpy(np.stack(list(readers.map(read, rng.choice(names, batch))))).to(DEV)
        update(s, opt, F.cross_entropy(net(x), (x.mean((1, 2, 3)) * 100).long().clamp(0, 99)))
        yield "train"


# ---- Sequences, sound and text ----

def lstm(s):
    """Recurrent language model that carries its memory from one chunk to the next"""
    words, d, batch, steps = 10000, s(512, 1024, 2048, 16), s(128, 256, 256, 4), s(64, 128, 256, 8)
    emb, rnn, out = nn.Embedding(words, d).to(DEV), nn.LSTM(d, d, s(2, 3, 2, 1), batch_first=True).to(DEV), nn.Linear(d, words).to(DEV)
    s.models = [emb, rnn, out]
    params, memory = [p for m in s.models for p in m.parameters()], None
    opt = torch.optim.SGD(params, 0.5)
    yield
    while True:
        x = ints(words, batch, steps + 1)
        h, memory = rnn(emb(x[:, :-1]), memory)
        memory = tuple(m.detach() for m in memory)
        loss = F.cross_entropy(out(h).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        s.loss = loss.detach()
        yield "train"


def forecast(s):
    """Dilated convolutions that predict the next values of many sensors"""
    w, batch, n, sensors = s(128, 256, 512, 8), s(512, 512, 256, 4), s(512, 2048, 2048, 64), 32
    net = nn.Sequential(nn.Conv1d(sensors, w, 1), *[nn.Sequential(nn.Conv1d(w, w, 3, padding=2 ** k, dilation=2 ** k), nn.ReLU(), nn.Dropout(0.1))
                        for k in range(s(8, 10, 10, 3))], nn.Conv1d(w, sensors, 1)).to(DEV)
    s.models, opt = [net], torch.optim.Adam(net.parameters(), 1e-3)
    t = torch.arange(n + 1, device=DEV) / 20
    yield
    while True:
        wave = torch.sin(t * (0.5 + torch.rand(batch, sensors, 1, device=DEV)) + 6 * torch.rand(batch, sensors, 1, device=DEV))
        update(s, opt, F.huber_loss(net(wave[..., :-1] + 0.1 * rand(batch, sensors, n)), wave[..., 1:]))
        yield "train"


def speech(s):
    """Speech recognition with clips of different lengths and the CTC loss"""
    d, batch, layers = s(256, 512, 512, 16), s(32, 48, 96, 2), s(6, 8, 12, 1)
    front = nn.Sequential(nn.Conv1d(80, d, 3, 2, 1), nn.GELU(), nn.Conv1d(d, d, 3, 2, 1), nn.GELU()).to(DEV)
    body = nn.ModuleList(nn.ModuleList([Block(d, 4), nn.Conv1d(d, d, 15, padding=7, groups=d)]) for _ in range(layers)).to(DEV)
    out = nn.Linear(d, 64).to(DEV)
    s.models = [front, body, out]
    opt = torch.optim.AdamW([p for m in s.models for p in m.parameters()], 3e-4)
    rng = np.random.default_rng(0)
    yield
    while True:
        frames = int(rng.integers(s(300, 300, 400, 64), s(1200, 2000, 3000, 96)))
        with half(s.name != "a"):
            x = front(rand(batch, 80, frames)).transpose(1, 2)
            for attend, slide in body:
                x = attend(x)
                x = x + slide(x.transpose(1, 2)).transpose(1, 2)
            logp = out(x).float().log_softmax(-1).transpose(0, 1)
        words = max(frames // 40, 1)
        update(s, opt, F.ctc_loss(logp, 1 + ints(63, batch, words), torch.full((batch,), len(logp)), torch.full((batch,), words)))
        yield "train"


def translate(s):
    """Encoder-decoder translation model with sentences of different lengths"""
    words, d, layers = 16000, s(256, 512, 768, 16), s(3, 6, 6, 1)
    emb = nn.Embedding(words, d).to(DEV)
    net = nn.Transformer(d, s(4, 8, 12, 2), layers, layers, 4 * d, batch_first=True).to(DEV)
    s.models = [emb, net]
    opt = torch.optim.AdamW([*emb.parameters(), *net.parameters()], 1e-4)
    rng, budget = np.random.default_rng(0), s(8192, 16384, 32768, 64)
    yield
    while True:
        n = int(rng.choice([16, 32, 64, 128, 256])) if not s.tiny else 8
        x, y = ints(words, budget // n, n), ints(words, budget // n, n)
        with half():
            mask = nn.Transformer.generate_square_subsequent_mask(n - 1, device=DEV)
            h = net(emb(x), emb(y[:, :-1]), tgt_mask=mask, tgt_is_causal=True)
            loss = F.cross_entropy((h @ emb.weight.T).float().flatten(0, 1) / d ** 0.5, y[:, 1:].flatten())
        update(s, opt, loss)
        yield "train"


def word2vec(s):
    """Word vectors from word pairs: huge table, almost no arithmetic"""
    words, d, batch = s(200_000, 1_000_000, 3_000_000, 500), s(128, 300, 300, 8), s(65536, 262144, 1_000_000, 64)
    a, b = (nn.Embedding(words, d, sparse=True).to(DEV) for _ in range(2))
    nn.init.normal_(a.weight, std=0.01)
    nn.init.normal_(b.weight, std=0.01)
    s.models, opt = [a, b], torch.optim.SGD([*a.parameters(), *b.parameters()], 0.1)
    yield
    while True:
        i, j, k = ints(words, batch), ints(words, batch), ints(words, batch, 5)
        v = a(i)
        update(s, opt, -F.logsigmoid((v * b(j)).sum(1)).mean() - F.logsigmoid(-(b(k) @ v[..., None])).mean())
        yield "train"


# ---- Tables, graphs and points ----

class Ranker(nn.Module):
    """Recommender: look up many ids in big tables, then a small network"""
    def __init__(self, rows, d, tables=16, sparse=True):
        super().__init__()
        self.rows, self.tables = rows, tables
        self.emb = nn.EmbeddingBag(rows * tables, d, mode="sum", sparse=sparse)
        self.top = mlp(tables * d + 13, 1024, 512, 1)

    def forward(self, dense, ids):
        ids = ids + self.rows * torch.arange(self.tables, device=ids.device)[None, :, None]
        return self.top(torch.cat([dense, self.emb(ids.flatten(0, 1)).view(len(dense), -1)], 1))[:, 0]


def recommend(s):
    """Click prediction with large lookup tables"""
    net, batch = Ranker(s(500_000, 1_000_000, 2_000_000, 200), s(32, 64, 128, 4)).to(DEV), s(16384, 32768, 65536, 16)
    s.models = [net]
    table, top = torch.optim.SparseAdam(net.emb.parameters(), 1e-3), torch.optim.Adam(net.top.parameters(), 1e-3)
    yield
    while True:
        dense, ids = rand(batch, 13), (torch.rand(batch, 16, 8, device=DEV) ** 4 * net.rows).long()
        table.zero_grad()
        update(s, top, F.binary_cross_entropy_with_logits(net(dense, ids), (dense[:, 0] > 0).float()))
        table.step()
        yield "train"


class Sage(nn.Module):
    """Graph network: average the neighbours, mix with the node itself"""
    def __init__(self, d, classes=47):
        super().__init__()
        self.lin = nn.ModuleList(nn.Linear(2 * i, o) for i, o in ((100, d), (d, d), (d, classes)))

    def forward(self, x, edges):
        for k, lin in enumerate(self.lin):
            src, dst = edges[k] if isinstance(edges, list) else edges
            total = torch.zeros_like(x).index_add_(0, dst, x[src])
            count = torch.zeros(len(x), 1, device=x.device).index_add_(0, dst, torch.ones(len(dst), 1, device=x.device))
            x = lin(torch.cat([x, total / count.clamp(min=1)], 1))
            x = x if k == 2 else F.relu(x)
        return x


def graph(s):
    """Graph network with neighbours picked by the CPU, so it comes in bursts"""
    nodes, d, batch = s(200_000, 1_000_000, 2_000_000, 500), s(256, 512, 1024, 8), s(1024, 4096, 8192, 8)
    links = np.random.default_rng(0).integers(0, nodes, (nodes, 15))
    feats, net, rng = torch.randn(nodes, 100), Sage(d).to(DEV), np.random.default_rng(1)
    s.models, opt = [net], torch.optim.Adam(net.parameters(), 3e-3)
    yield
    while True:
        seeds = ids = rng.choice(nodes, batch, replace=False)
        edges = []
        for fan in (15, 10, 5):
            near = links[ids, :fan]
            edges.append((near.ravel(), np.repeat(ids, fan)))
            ids = np.unique(np.concatenate([ids, near.ravel()]))
        local = [(torch.from_numpy(np.searchsorted(ids, a)).to(DEV), torch.from_numpy(np.searchsorted(ids, b)).to(DEV)) for a, b in edges[::-1]]
        out = net(feats[torch.from_numpy(ids)].to(DEV), local)[torch.from_numpy(np.searchsorted(ids, seeds)).to(DEV)]
        update(s, opt, F.cross_entropy(out, torch.from_numpy(seeds % 47).to(DEV)))
        yield "train"


def points(s):
    """Point clouds: find each point's neighbours, then learn from them"""
    n, k, batch, d = s(1024, 2048, 4096, 32), s(16, 20, 32, 4), s(48, 32, 24, 2), s(64, 96, 128, 8)
    nets = nn.ModuleList([mlp(6, d, d), mlp(2 * d, 2 * d, 2 * d), mlp(4 * d, 4 * d, 4 * d)]).to(DEV)
    head = mlp(4 * d, 256, 40).to(DEV)
    s.models, opt = [nets, head], torch.optim.AdamW([*nets.parameters(), *head.parameters()], 1e-3)
    yield
    while True:
        x = rand(batch, n, 3)
        for net in nets:
            near = torch.cdist(x, x).topk(k, largest=False).indices
            around = torch.gather(x[:, None].expand(-1, n, -1, -1), 2, near[..., None].expand(-1, -1, -1, x.shape[2]))
            x = net(torch.cat([around - x[:, :, None], x[:, :, None].expand_as(around)], 3)).amax(2)
        update(s, opt, F.cross_entropy(head(x.amax(1)), ints(40, batch)))
        yield "train"


def ensemble(s):
    """Hundreds of small networks trained at once, as in a settings search"""
    many, d, batch = s(64, 256, 512, 4), s(128, 256, 256, 8), s(1024, 1024, 2048, 16)
    w = [nn.Parameter(torch.randn(many, i, o, device=DEV) / i ** 0.5) for i, o in ((40, d), (d, d), (d, 1))]
    s.models, rates = w, torch.logspace(-4, -2, many, device=DEV)[:, None, None]
    yield
    while True:
        x = rand(batch, 40)
        y, h = x[:, :5].sum(1, keepdim=True).sin(), x.expand(many, -1, -1)
        h = torch.relu(torch.bmm(torch.relu(torch.bmm(h, w[0])), w[1])) @ w[2]
        loss = ((h - y) ** 2).mean((1, 2)).sum()
        with torch.no_grad():
            for p, g in zip(w, torch.autograd.grad(loss, w)):
                p.sub_(rates * g)
        s.loss = loss.detach()
        yield "train"


# ---- Science ----

class Spectral(nn.Module):
    def __init__(self, d, modes):
        super().__init__()
        self.modes, self.side = modes, nn.Conv2d(d, d, 1)
        self.w = nn.Parameter(torch.randn(d, d, modes, modes, 2) / d)

    def forward(self, x):
        f, m = torch.fft.rfft2(x), self.modes
        out = torch.zeros_like(f)
        out[..., :m, :m] = torch.einsum("bixy,ioxy->boxy", f[..., :m, :m], torch.view_as_complex(self.w))
        return F.gelu(torch.fft.irfft2(out, s=x.shape[-2:]) + self.side(x))


def fourier(s):
    """Fourier neural operator that learns to solve heat flow; mostly FFTs"""
    d, size, batch = s(32, 64, 64, 4), s(128, 256, 512, 16), s(32, 32, 16, 2)
    net = nn.Sequential(nn.Conv2d(1, d, 1), *[Spectral(d, s(16, 24, 32, 4)) for _ in range(4)], nn.Conv2d(d, 1, 1)).to(DEV)
    s.models, opt = [net], torch.optim.Adam(net.parameters(), 1e-3)
    k = torch.fft.fftfreq(size, device=DEV)
    decay = torch.exp(-400 * (k[:, None] ** 2 + k[None, :size // 2 + 1].abs() ** 2))
    yield
    while True:
        x = rand(batch, 1, size, size)
        update(s, opt, F.mse_loss(net(x), torch.fft.irfft2(torch.fft.rfft2(x) * decay, s=(size, size))))
        yield "train"


def flow(s):
    """Normalizing flow: learns a probability distribution through invertible steps"""
    d, w, batch = s(64, 256, 512, 8), s(512, 1024, 2048, 16), s(8192, 16384, 16384, 32)
    nets = nn.ModuleList(mlp(d // 2, w, w, d) for _ in range(s(8, 12, 16, 2))).to(DEV)
    s.models, opt = [nets], torch.optim.Adam(nets.parameters(), 1e-4)
    yield
    while True:
        x = rand(batch, d) * (1 + ints(3, batch, 1))
        a, b, logdet = x[:, ::2], x[:, 1::2], 0
        for net in nets:
            scale, shift = net(a).chunk(2, 1)
            scale = torch.tanh(scale)
            a, b, logdet = b * scale.exp() + shift, a, logdet + scale.sum(1)
        update(s, opt, ((a ** 2 + b ** 2).sum(1) / 2 - logdet).mean() / d)
        yield "train"


def physics(s):
    """Learns the solution of a wave equation from its derivatives"""
    w, batch = s(256, 512, 1024, 8), s(65536, 131072, 131072, 32)
    net = nn.Sequential(*[m for i in range(6) for m in (nn.Linear(w if i else 2, w), nn.Tanh())], nn.Linear(w, 1)).to(DEV)
    s.models, opt = [net], torch.optim.Adam(net.parameters(), 1e-3)
    grad = lambda y, x: torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    yield
    while True:
        xt = torch.rand(batch, 2, device=DEV, requires_grad=True)
        first = grad(net(xt), xt)
        uxx, utt = grad(first[:, 0], xt)[:, 0], grad(first[:, 1], xt)[:, 1]
        edge = torch.stack([torch.rand(batch, device=DEV), torch.zeros(batch, device=DEV)], 1)
        update(s, opt, ((utt - uxx) ** 2).mean() + ((net(edge)[:, 0] - torch.sin(math.pi * edge[:, 0])) ** 2).mean())
        yield "train"


def gaussian(s):
    """Gaussian process: learns three numbers using very large matrix factorizations"""
    n = s(4000, 8000, 14000, 64)
    x = torch.randn(n, 8, device=DEV, dtype=torch.float64)
    y, theta = x[:, :1].sin(), torch.zeros(3, device=DEV, dtype=torch.float64, requires_grad=True)
    s.models, opt = [theta], torch.optim.Adam([theta], 0.01)
    far = torch.cdist(x, x) ** 2
    yield
    while True:
        cover = theta[0].exp() * torch.exp(-far * theta[1].exp() / 16) + (theta[2].exp() / 10 + 1e-4) * torch.eye(n, device=DEV, dtype=far.dtype)
        L = torch.linalg.cholesky(cover)
        update(s, opt, (0.5 * (y * torch.cholesky_solve(y, L)).sum() + L.diagonal().log().sum()) / n)
        yield "train"


# ---- Other ways to learn ----

def ppo(s):
    """Learns to balance poles; the simulation and the learning share the GPU"""
    envs, steps, w = s(4096, 16384, 65536, 16), s(64, 128, 64, 8), s(256, 512, 1024, 16)
    actor, critic = mlp(4, w, w, 2).to(DEV), mlp(4, w, w, 1).to(DEV)
    s.models, opt = [actor, critic], torch.optim.Adam([*actor.parameters(), *critic.parameters()], 3e-4)
    state = 0.1 * rand(envs, 4)

    def move(state, push):
        x, v, a, w_ = state.unbind(1)
        force, sin, cos = (2 * push - 1) * 10.0, torch.sin(a), torch.cos(a)
        t = (force + 0.05 * w_ ** 2 * sin) / 1.1
        turn = (9.8 * sin - cos * t) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1))
        new = torch.stack([x + 0.02 * v, v + 0.02 * (t - 0.05 * turn * cos / 1.1), a + 0.02 * w_, w_ + 0.02 * turn], 1)
        fell = (new[:, 0].abs() > 2.4) | (new[:, 2].abs() > 0.2)
        return torch.where(fell[:, None], 0.1 * torch.randn_like(new), new), (~fell).float()
    yield
    while True:
        seen = []
        with torch.no_grad():
            for _ in range(steps):
                logits = actor(state)
                push = torch.distributions.Categorical(logits=logits).sample()
                new, reward = move(state, push)
                seen.append((state, push, logits.log_softmax(1).gather(1, push[:, None])[:, 0], reward))
                state = new
            last = critic(state)[:, 0]
        yield "infer"
        returns, total = [], last
        for *_, reward in reversed(seen):
            total = reward * (1 + 0.99 * total)
            returns.append(total)
        x, push, old, _ = (torch.cat(t) for t in zip(*seen))
        target = torch.cat(returns[::-1])
        for part in torch.randperm(len(x), device=DEV).chunk(4):
            logp = actor(x[part]).log_softmax(1).gather(1, push[part, None])[:, 0]
            value = critic(x[part])[:, 0]
            gain = target[part] - value.detach()
            ratio = (logp - old[part]).exp()
            policy = -torch.min(ratio * gain, ratio.clamp(0.8, 1.2) * gain).mean()
            update(s, opt, policy / gain.std().clamp(min=1e-3) + F.huber_loss(value, target[part]))
            yield "train"


def dqn(s):
    """Game-playing agent with a CPU simulator, so the GPU is mostly idle"""
    w, batch, plays = s(128, 256, 512, 16), s(256, 1024, 4096, 16), s(20, 50, 100, 5)
    net, rng = mlp(64, w, w, 8).to(DEV), np.random.default_rng(0)
    frozen, memory = copy.deepcopy(net), np.zeros((s(50_000, 100_000, 200_000, 100), 130), "float32")
    s.models, opt, filled, state = [net], torch.optim.Adam(net.parameters(), 1e-4), 0, rng.normal(size=64)
    world = rng.normal(size=(8, 64, 64)) / 8
    yield
    while True:
        for _ in range(plays):
            with torch.no_grad():
                best = int(net(torch.as_tensor(state, dtype=torch.float32, device=DEV)[None]).argmax())
            act = best if rng.random() > 0.1 else int(rng.integers(8))
            new = np.tanh(world[act] @ state + 0.1 * rng.normal(size=64))
            memory[filled % len(memory)] = np.r_[state, new, act, new[0]]
            state, filled = new, filled + 1
        yield "infer"
        x = torch.from_numpy(memory[rng.integers(0, min(filled, len(memory)), batch)]).to(DEV)
        with torch.no_grad():
            target = x[:, 129] + 0.95 * frozen(x[:, 64:128]).amax(1)
        update(s, opt, F.huber_loss(net(x[:, :64]).gather(1, x[:, 128:129].long())[:, 0], target))
        if s.due("copy", 10):
            frozen.load_state_dict(net.state_dict())
        yield "train"


def evolution(s, learn=True):
    """Changes the weights by trial and error, with no backward pass at all"""
    d, n, batch = s(256, 512, 1024, 8), s(64, 64, 128, 4), s(256, 256, 256, 8)
    w = [torch.randn(i, o, device=DEV) / i ** 0.5 for i, o in ((64, d), (d, d), (d, 10))]
    s.models = w
    yield
    while True:
        x = rand(batch, 64)
        y = x[:, :10].argmax(1)
        noise = [torch.randn(n, *p.shape, device=DEV) for p in w]
        scores = []
        for sign in (1, -1):
            h = x.expand(n, -1, -1)
            for k, (p, e) in enumerate(zip(w, noise)):
                h = torch.bmm(h, p + sign * 0.02 * e)
                h = h if k == 2 else torch.tanh(h)
            scores.append(F.cross_entropy(h.flatten(0, 1), y.repeat(n), reduction="none").view(n, -1).mean(1))
        step = (scores[0] - scores[1]) / (0.04 * n)
        for p, e in zip(w, noise):
            change = torch.einsum("n,nio->io", step, e)
            if learn:
                p.sub_(0.01 * change)
        s.loss = scores[0].mean()
        yield "train" if learn else "infer"


def federated(s):
    """Many clients take turns: load weights from the host, learn a little, average on the CPU"""
    w, batch, clients = s(64, 96, 128, 8), s(64, 128, 256, 4), s(8, 16, 24, 2)
    net = nn.Sequential(conv(3, w), conv(w, 2 * w, 3, 2), conv(2 * w, 4 * w, 3, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, 10)).to(DEV)
    s.models, shared = [net], {k: v.cpu().clone() for k, v in net.state_dict().items()}
    yield
    while True:
        total = {k: torch.zeros_like(v) for k, v in shared.items()}
        for _ in range(clients):
            net.load_state_dict(shared)
            opt = torch.optim.SGD(net.parameters(), 0.01)
            for _ in range(s(10, 20, 10, 2)):
                x = rand(batch, 3, 32, 32)
                update(s, opt, F.cross_entropy(net(x), (x.mean((1, 2, 3)) > 0).long()))
                yield "train"
            for k, v in net.state_dict().items():
                total[k] += v.cpu() / clients
        shared = total


def private(s, learn=True):
    """Privacy-preserving learning: a separate gradient for every example"""
    from torch.func import functional_call, grad, vmap
    w, batch, size = s(32, 48, 64, 4), s(256, 256, 512, 4), s(32, 48, 48, 16)
    net = nn.Sequential(conv(3, w), conv(w, 2 * w, 3, 2), conv(2 * w, 2 * w, 3, 2), nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(32 * w, 10)).to(DEV)
    s.models, params = [net], dict(net.named_parameters())
    one = lambda p, x, y: F.cross_entropy(functional_call(net, p, (x[None],)), y[None])
    each = vmap(grad(one), in_dims=(None, 0, 0))
    fisher = {k: torch.zeros_like(v) for k, v in params.items()}
    yield
    while True:
        g = each({k: v.detach() for k, v in params.items()}, rand(batch, 3, size, size), ints(10, batch))
        with torch.no_grad():
            if learn:
                size_of = sum(v.flatten(1).pow(2).sum(1) for v in g.values()).sqrt()
                for k, p in params.items():
                    clipped = torch.einsum("b,b...->...", (1 / size_of).clamp(max=1), g[k])
                    p.sub_(0.05 * (clipped + 0.5 * torch.randn_like(p)) / batch)
                s.loss = size_of.mean()
            else:                                   # only measures how sensitive each weight is
                for k in fisher:
                    fisher[k] += g[k].pow(2).mean(0)
        yield "train" if learn else "infer"


PROGRAMS = {f.__name__: f for f in (
    gan, vae, unet, detector, video, superres, mae, byol, distill, diskfed, lstm, forecast, speech, translate, word2vec, recommend,
    graph, points, ensemble, fourier, flow, physics, gaussian, ppo, dqn, evolution, federated, private)}

if __name__ == "__main__":
    main(PROGRAMS, Torch())
