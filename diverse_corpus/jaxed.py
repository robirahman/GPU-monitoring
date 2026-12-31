#!/usr/bin/env python3
"""The same three kinds of work in JAX, which compiles a whole step into one GPU program.

    venv-diverse-jax/bin/python diverse_corpus/jaxed.py mixer --setting a --duration 480
"""
import os
import sys

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diverse_corpus.harness import Jax, main


def layers(key, sizes):
    return [(jax.random.normal(k, (i, o)) / i ** 0.5, jnp.zeros(o)) for k, i, o in zip(jax.random.split(key, len(sizes)), sizes, sizes[1:])]


def dense(p, x):
    return x @ p[0] + p[1]


def adam(loss, rate=1e-3):
    """One compiled step: gradient, moments, update"""
    @jax.jit
    def step(p, m, v, t, *data):
        value, g = jax.value_and_grad(loss)(p, *data)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        fix = jnp.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
        return jax.tree.map(lambda a, b, c: a - rate * fix * b / (jnp.sqrt(c) + 1e-8), p, m, v), m, v, value
    return step


def learn(s, params, loss, data):
    step, key, t = adam(loss), jax.random.key(1), 0
    m = v = jax.tree.map(jnp.zeros_like, params)
    s.models[:] = [params]
    params, m, v, s.loss = step(params, m, v, 1, *data(key))           # compile before the clock starts
    yield
    while True:
        key, t = jax.random.split(key)[0], t + 1
        params, m, v, s.loss = step(params, m, v, t + 1, *data(key))
        s.models[:] = [params]
        yield "train"


def mixing(s):
    """The mixer network: its weights, how to run it, and random pictures"""
    d, n, depth, batch = s(256, 512, 768, 8), s(196, 196, 256, 16), s(8, 12, 16, 2), s(256, 512, 512, 4)
    keys = jax.random.split(jax.random.key(0), 2 * depth + 2)
    params = dict(first=layers(keys[0], (192, d)), last=layers(keys[1], (d, 100)),
                  across=[layers(k, (n, 2 * n, n)) for k in keys[2::2]], within=[layers(k, (d, 4 * d, d)) for k in keys[3::2]])

    def two(p, x):
        return dense(p[1], jax.nn.gelu(dense(p[0], x)))

    def net(p, x):
        x = dense(p["first"][0], x)
        for a, w in zip(p["across"], p["within"]):
            norm = lambda x: (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)
            x = x + two(a, norm(x).swapaxes(1, 2)).swapaxes(1, 2)
            x = x + two(w, norm(x))
        return dense(p["last"][0], x.mean(1))

    def data(key):
        x = jax.random.normal(key, (batch, n, 192))
        return x, (jnp.abs(x[:, 0, 0]) * 40).astype(int).clip(0, 99)
    return params, net, data


def mixer(s):
    """Trains an image network made only of dense layers, compiled as one step"""
    params, net, data = mixing(s)
    return learn(s, params, lambda p, x, y: -jnp.take_along_axis(jax.nn.log_softmax(net(p, x)), y[:, None], 1).mean(), data)


def mixerserve(s):
    """The same network answering batches of requests"""
    params, net, data = mixing(s)
    s.models[:] = [params]
    run, key = jax.jit(lambda key: net(params, data(key)[0]).argmax(1)), jax.random.key(1)
    run(key)
    yield
    while True:
        key = jax.random.split(key)[0]
        jax.device_get(run(key))
        yield "infer"


def orbit(s):
    """Trains a network that describes motion, by running a simulation through it and back"""
    d, batch, steps = s(128, 256, 512, 8), s(4096, 8192, 16384, 16), s(50, 100, 100, 4)
    true = jnp.array([[-0.1, 2.0], [-2.0, -0.1]])

    def travel(rate, x):
        def step(x, _):
            k = rate(x)
            x = x + 0.05 * rate(x + 0.025 * k)
            return x, x
        return jax.lax.scan(step, x, None, steps)[1]

    def loss(p, x):
        rate = lambda x: dense(p[2], jnp.tanh(dense(p[1], jnp.tanh(dense(p[0], x ** 3)))))
        return ((travel(rate, x) - travel(lambda x: x ** 3 @ true, x)) ** 2).mean()
    return learn(s, layers(jax.random.key(0), (2, d, d, 2)), loss, lambda key: (jax.random.uniform(key, (batch, 2), minval=-1, maxval=1),))


def reactor(s):
    """Two chemicals spreading and reacting on a grid, compiled into one long loop"""
    n = s(2048, 4096, 8192, 64)
    a = jnp.ones((n, n))
    patches = jax.random.uniform(jax.random.key(0), (n // 16, n // 16)) < 0.2
    b = 0.5 * jnp.repeat(jnp.repeat(patches, 16, 0), 16, 1).astype(jnp.float32)

    @jax.jit
    def many(a, b):
        def step(_, ab):
            a, b = ab
            spread = lambda x: sum(jnp.roll(x, k, d) for d in (0, 1) for k in (1, -1)) - 4 * x
            react = a * b * b
            return a + 0.2 * spread(a) - react + 0.035 * (1 - a), b + 0.1 * spread(b) + react - 0.095 * b
        return jax.lax.fori_loop(0, 50, step, (a, b))
    a, b = many(a, b)
    yield
    while True:
        a, b = many(a, b)
        yield "nonml"


PROGRAMS = {f.__name__: f for f in (mixer, orbit, mixerserve, reactor)}

if __name__ == "__main__":
    main(PROGRAMS, Jax())
