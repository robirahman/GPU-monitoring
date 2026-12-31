#!/usr/bin/env python3
"""Programs that run a model without changing its weights. Some go backwards through it anyway.

    python diverse_corpus/infer.py diffuse --setting a --duration 480
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diverse_corpus import train
from diverse_corpus.harness import Torch, main
from diverse_corpus.train import DEV, Detector, Ranker, Sage, UNet, conv, half, ints, rand

still = torch.no_grad()


def diffuse(s):
    """Image generation: a U-Net removes noise step by step, twice per step for guidance"""
    size, batch = s(64, 96, 128, 16), s(16, 16, 32, 2)
    net = UNet(s(128, 192, 256, 8), 4, 4).to(DEV).eval()
    s.models = [net]
    yield
    while True:
        x = rand(batch, 4, size, size)
        for t in range(s(30, 50, 30, 2)):
            with still, half():
                a, b = net(torch.cat([x, x + 0.1])).float().chunk(2)
            x = 0.98 * x - 0.02 * (a + 5 * (b - a)).tanh()
            yield "infer"
        x.clamp(-1, 1).cpu()


def beam(s):
    """Translation that keeps several candidate sentences and grows them word by word"""
    words, d, width, batch = 16000, s(512, 768, 1024, 16), s(4, 5, 8, 2), s(16, 32, 64, 2)
    emb = nn.Embedding(words, d).to(DEV)
    net = nn.Transformer(d, s(8, 12, 16, 2), s(6, 6, 12, 1), s(6, 6, 12, 1), 4 * d, batch_first=True).to(DEV).eval()
    s.models, rng = [emb, net], np.random.default_rng(0)
    yield
    while True:
        n = int(rng.integers(s(16, 16, 32, 4), s(64, 128, 256, 8)))
        with still, half():
            memory = net.encoder(emb(ints(words, batch, n))).repeat_interleave(width, 0)
            out, score = ints(words, batch * width, 1), torch.zeros(batch, width, device=DEV)
            for _ in range(min(n, s(64, 96, 128, 4))):
                h = net.decoder(emb(out), memory)[:, -1]
                logp = (h @ emb.weight.T).float().log_softmax(-1).view(batch, width, -1)
                score, pick = (score[..., None] + logp).flatten(1).topk(width)
                rows = (pick // words + width * torch.arange(batch, device=DEV)[:, None]).flatten()
                out = torch.cat([out[rows], (pick % words).view(-1, 1)], 1)
                yield "infer"


def watch(s):
    """Object detection on camera frames that arrive at a steady rate"""
    net, cameras, size = Detector(s(32, 64, 96, 4)).to(DEV).eval(), s(4, 16, 32, 1), s(416, 640, 800, 32)
    s.models, gap, following = [net], 1 / s(10, 15, 15, 200), time.time()
    yield
    while True:
        frames = torch.randint(0, 255, (cameras, 3, size, size), dtype=torch.uint8).to(DEV)
        with still, half():
            out = net(frames / 255).float()
        for one in out:                             # drop boxes that overlap a better one
            best, order = one[:80].amax(0).topk(min(200, one.shape[1]))
            boxes = one[80:, order].T.sigmoid()
            low, high = torch.maximum(boxes[:, None, :2], boxes[None, :, :2]), torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
            (((high - low).clamp(min=0).prod(2)).triu(1).amax(0) < 0.5).logical_and(best > 0).sum().cpu()
        yield "infer"
        following = max(following + gap, time.time() - 1)
        time.sleep(max(0, following - time.time()))


def adscore(s):
    """Recommender answering requests that come in waves"""
    net, rng = Ranker(s(1_000_000, 2_000_000, 6_000_000, 200), s(32, 64, 128, 4), sparse=False).to(DEV).eval(), np.random.default_rng(0)
    s.models, begin = [net], time.time()
    yield
    while True:
        busy = 0.55 + 0.45 * np.sin((time.time() - begin) / s(5, 12, 25, 1))
        for _ in range(rng.poisson(s(20, 40, 60, 2) * busy) + 1):
            batch = int(rng.integers(256, s(4096, 16384, 32768, 300)))
            with still:
                net(rand(batch, 13), ints(net.rows, batch, 16, 8)).topk(20).indices.cpu()
        yield "infer"
        time.sleep(0.05 * (1 - busy))


def wholegraph(s):
    """Graph network run over every node of a large graph at once"""
    nodes, d = s(200_000, 500_000, 1_000_000, 200), s(256, 512, 512, 8)
    net, x = Sage(d).to(DEV).eval(), rand(nodes, 100)
    s.models, edges = [net], (ints(nodes, nodes * 15), ints(nodes, nodes * 15))
    yield
    while True:
        with still:
            net(x, edges).argmax(1).bincount(minlength=47).cpu()
        x = x.roll(1, 0)
        yield "infer"


def attack(s):
    """Changes images to fool a frozen model: forward and backward, but no learning"""
    w, batch, size = s(48, 96, 128, 8), s(64, 64, 96, 2), s(160, 192, 224, 16)
    net = nn.Sequential(conv(3, w, 3, 2), conv(w, 2 * w, 3, 2), conv(2 * w, 4 * w, 3, 2), *[conv(4 * w, 4 * w) for _ in range(6)],
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, 1000)).to(DEV).requires_grad_(False)
    s.models = [net]
    yield
    while True:
        x, y = rand(batch, 3, size, size), ints(1000, batch)
        change = torch.zeros_like(x)
        for _ in range(s(20, 40, 40, 2)):
            change.requires_grad_(True)
            with half():
                loss = F.cross_entropy(net(x + change), y)
            slope, = torch.autograd.grad(loss, change)
            change = (change.detach() + 0.01 * slope.sign()).clamp(-0.1, 0.1)
            yield "infer"


def sensitivity(s):
    """The privacy trainer's separate gradients, used only to measure each weight's importance"""
    return train.private(s, learn=False)


def trialrun(s):
    """The evolution trainer's exact work with the weight change thrown away"""
    return train.evolution(s, learn=False)


def uncertainty(s):
    """Runs every batch many times with random parts switched off, to see how much answers vary"""
    w, batch, size = s(64, 96, 160, 8), s(128, 128, 256, 2), s(128, 160, 224, 16)
    net = nn.Sequential(conv(3, w, 7, 2), nn.Dropout(0.2), conv(w, 2 * w, 3, 2), nn.Dropout(0.2), conv(2 * w, 4 * w, 3, 2), nn.Dropout(0.2),
                        conv(4 * w, 4 * w), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, 100)).to(DEV).train()
    s.models = [net]
    yield
    while True:
        x = rand(batch, 3, size, size)
        with still, half():
            answers = torch.stack([net(x).float().softmax(1) for _ in range(s(20, 30, 50, 2))])
        answers.var(0).sum(1).cpu()
        yield "infer"


def enlarge(s):
    """Upscales very large pictures tile by tile and copies the result back"""
    w, side, batch = s(64, 96, 128, 8), s(2048, 4096, 8192, 64), s(16, 16, 32, 2)
    net = nn.Sequential(nn.Conv2d(3, w, 3, padding=1), *[nn.Sequential(nn.Conv2d(w, w, 3, padding=1), nn.ReLU()) for _ in range(s(12, 16, 24, 2))],
                        nn.Conv2d(w, 12, 3, padding=1), nn.PixelShuffle(2)).to(DEV).eval()
    s.models, tile = [net], s(256, 256, 256, 32)
    yield
    while True:
        tiles = torch.rand(3, side, side).unfold(1, tile, tile).unfold(2, tile, tile).flatten(1, 2).transpose(0, 1)
        for part in tiles.split(batch):
            with still, half():
                net(part.contiguous().to(DEV)).float().cpu()
            yield "infer"


def listen(s):
    """Many live audio streams through a recurrent network: small, constant work"""
    d, streams, layers = s(256, 512, 1024, 8), s(64, 256, 1024, 4), s(2, 3, 4, 1)
    net, out = nn.GRU(80, d, layers, batch_first=True).to(DEV).eval(), nn.Linear(d, 40).to(DEV)
    s.models, memory = [net, out], torch.zeros(layers, streams, d, device=DEV)
    yield
    while True:
        with still:
            h, memory = net(torch.randn(streams, 10, 80).to(DEV), memory)
            out(h).argmax(-1).cpu()
        yield "infer"
        time.sleep(s(0.05, 0.03, 0.01, 0.001))


PROGRAMS = {f.__name__: f for f in (diffuse, beam, watch, adscore, wholegraph, attack, sensitivity, trialrun, uncertainty, enlarge, listen)}

if __name__ == "__main__":
    main(PROGRAMS, Torch())
