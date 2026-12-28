"""Small CPU recurrent PPO audit for rotated Symbolic Alchemy."""

import argparse
import json
import resource
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

H = 48
T = 150
B = 64
A = 22
ROOT = Path("scratch/chem")
one = jax.nn.one_hot
sigmoid = jax.nn.sigmoid


def init(seed):
    rng = np.random.default_rng(seed)

    def w(n, m, gain=1.0):
        return j.asarray(rng.normal(size=(n, m)) * (gain / np.sqrt(n)), j.float32)

    return {
        "x": w(21 + 6 + 2 + A + 4, 3 * H),
        "h": w(H, 3 * H),
        "b": j.zeros(3 * H),
        "stone": w(7, 24),
        "context": w(H, 24),
        "head": w(24, 7, 0.1),
        "stop": w(H, 1, 0.1),
        "v": w(H, 1),
    }


def net(p, h, x, valid):
    i, z, c = j.split(x @ p["x"] + p["b"], 3, -1)
    u, v, w = j.split(h @ p["h"], 3, -1)
    h = h + sigmoid(i + u) * (j.tanh(c + sigmoid(z + v) * w) - h)
    stones = x[:, :21].reshape(-1, 3, 7)
    a = j.tanh(stones @ p["stone"] + (h @ p["context"])[:, None, :]) @ p["head"]
    logits = j.concatenate((a.reshape(-1, 21), h @ p["stop"]), 1)
    return h, j.where(valid, logits, -1e8), (h @ p["v"])[:, 0]


def draw(key, db, n):
    k = jax.random.split(key, 6)
    rand = lambda i, m: jax.random.randint(k[i], (n,), 0, m)
    g = jax.random.choice(k[2], 109, (n,), p=db["prior"])
    x = jax.random.randint(k[4], (n, 10, 3), 0, 8)
    colors = jax.random.randint(k[5], (n, 10, 12), 0, 6)
    return {
        "m": rand(0, 48),
        "s": rand(1, 8),
        "g": g,
        "r": rand(3, 4),
        "x": x,
        "c": one(colors, 6, dtype=j.int32).sum(2),
    }


def rollout(p, db, d, key, mode="play", forced=None, boundary=None):
    n = len(d["m"])
    idx = j.arange(n)
    v = db["view"][d["s"], d["r"]]
    latent = j.argsort(db["colors"][d["m"]])
    transitions = db["trans"][d["g"][:, None, None], j.arange(9)[None, :, None], latent[:, None, :]]
    start = (j.zeros((n, H)), d["x"][:, 0], d["c"][:, 0], j.zeros(n, bool), j.zeros((n, A + 4)))

    def step(state, t):
        h, st, ct, done, prev = state
        k = t // 15
        first = t % 15 == 0
        st, ct = j.where(first, d["x"][:, k], st), j.where(first, d["c"][:, k], ct)
        done = done & ~first
        if mode == "reset":
            h = j.where(first, 0.0, h)
        if mode == "replace":
            h = j.where(first, boundary[k], h)
        prev = j.where(first, 0.0, prev)
        vis = v[idx[:, None], st]
        choices = j.concatenate((ct > 0, j.ones((n, 1), bool)), axis=1)
        valid = ((st != 8)[:, :, None] & choices[:, None, :]).reshape(n, 21)
        active = ~done & valid.any(-1)
        valid = j.concatenate((valid & active[:, None], j.ones((n, 1), bool)), 1)
        clock = j.broadcast_to(j.stack([k / 9.0, (t % 15) / 14.0]), (n, 2))
        x = j.concatenate((vis.reshape(n, -1), ct / 3.0, clock, prev), 1)
        hn, logits, val = net(p, h, x, valid)
        a = jax.random.categorical(jax.random.fold_in(key, t), logits).astype(j.int32)
        if forced is not None:
            a = j.where(t < len(forced), forced[t], a)
        i, b = j.minimum(a // 7, 2), a % 7
        old = st[idx, i]
        nxt = j.where(b == 6, 8, transitions[idx, old, j.minimum(b, 5)])
        nxt = j.where(a == 21, old, nxt)
        before = v[idx, old, 3:].argmax(-1)
        after = v[idx, nxt, 3:].argmax(-1)
        reward = j.where(b == 6, j.where(before == 3, 15, 2 * before - 3), 0).astype(j.float32)
        delta = j.where((b == 6) | (a == 21), 2, after - before)
        prev = j.concatenate((one(a, A), one(delta + 1, 4)), 1)
        lp = jax.nn.log_softmax(logits)[idx, a]
        st = st.at[idx, i].set(nxt)
        ct = ct - one(j.where(a == 21, 6, b), 6, dtype=j.int32)
        state = (j.where(active[:, None], hn, h), st, ct, done | (a == 21), prev)
        return state, (x, valid, active, a, lp, val, reward, h, delta)

    return jax.lax.scan(step, start, j.arange(T))[1]


def update(p, opt, key, db, tx):
    env, act = jax.random.split(key)
    x, valid, active, a, lp, v, r, _, _ = rollout(p, db, draw(env, db, B), act)

    def gae(state, data):
        boot, adv = state
        reward, val, use = data
        error = reward / 15.0 + 0.995 * boot - val
        adv = j.where(use, error + 0.995 * 0.95 * adv, adv)
        return (j.where(use, val, boot), adv), adv

    zero = j.zeros(B)
    _, adv = jax.lax.scan(gae, (zero, zero), (r, v, active), reverse=True)
    target = adv + v
    avg = lambda z: (z * active).sum() / active.sum()
    norm = (adv - avg(adv)) / j.sqrt(avg((adv - avg(adv)) ** 2) + 1e-6)

    def loss(params):
        def step(h, data):
            obs, mask, use = data
            hn, logits, vn = net(params, h, obs, mask)
            return j.where(use[:, None], hn, h), (logits, vn)

        _, (logits, vn) = jax.lax.scan(step, j.zeros((B, H)), (x, valid, active))
        logpi = jax.nn.log_softmax(logits)
        ratio = j.exp(j.take_along_axis(logpi, a[..., None], axis=-1)[..., 0] - lp)
        actor = -j.minimum(ratio * norm, j.clip(ratio, 0.8, 1.2) * norm)
        return avg(actor + 0.25 * (vn - target) ** 2 + 0.01 * (j.exp(logpi) * logpi).sum(-1))

    def epoch(state, _):
        p, opt = state
        grad = jax.grad(loss)(p)
        updates, opt = tx.update(grad, opt, p)
        return (optax.apply_updates(p, updates), opt), None

    return jax.lax.scan(epoch, (p, opt), None, length=3)[0], j.array(
        [r.sum() / B, active.sum() / B]
    )


def load(name):
    with np.load(ROOT / (name + ".npz")) as file:
        return {k: j.asarray(file[k]) for k in file.files}


def train(seed, steps):
    start = time.perf_counter()
    db = load("tables")
    p = init(seed)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(0.001))
    opt = tx.init(p)
    run = jax.jit(lambda p, opt, key: update(p, opt, key, db, tx))
    key = jax.random.key(seed)
    metrics = []
    for i in range(steps):
        (p, opt), stats = run(p, opt, jax.random.fold_in(key, i))
        metrics.append(np.asarray(stats))
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == steps:
            elapsed = time.perf_counter() - start
            print(seed, i + 1, round(elapsed, 2), np.mean(metrics[-50:], 0), flush=True)
            if i == 0:
                first = elapsed
    np.savez(ROOT / f"p{seed}.npz", **p)
    np.savetxt(
        ROOT / f"history{seed}.csv", metrics, delimiter=",", header="return,decisions", fmt="%.6f"
    )
    meta = {
        "seed": seed,
        "updates": steps,
        "worlds": B * steps,
        "decisions": round(sum(float(s[1]) * B for s in metrics)),
        "elapsed": elapsed,
        "first_update": first,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "jax": jax.__version__,
        "platform": jax.default_backend(),
    }
    (ROOT / f"train{seed}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("updates", type=int)
    args = parser.parse_args()
    train(args.seed, args.updates)
