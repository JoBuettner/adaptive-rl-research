"""Small reward-only PPO with shared scores over public episodic retrievals."""

import argparse
import json
import resource
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from .learn import draw, load, one

ROOT = Path("scratch/acquire")
B = 64
# Category of action (potion, deposit, stop), value, exact outcome, two sign memories,
# one vs multiple remaining copies, stage. Cache the shared MLP over possible inputs.
DIMS = (4, 4, 3, 3, 2, 3)
BASE = int(np.prod(DIMS))
COUNT = BASE + 12 + 3


def descriptors():
    rows = np.zeros((COUNT, 3 + sum(DIMS)), np.float32)
    for i in range(COUNT):
        kind = int(i >= BASE) + int(i >= BASE + 12)
        rows[i, kind] = 1
        if not kind:
            parts = np.unravel_index(i, DIMS)
        else:
            parts = [(i - BASE) // 3 if kind == 1 else None, None, None, None, None, (i - BASE) % 3]
        offset = 3
        for num, width in zip(parts, DIMS, strict=True):
            if num is not None:
                rows[i, offset + num] = 1
            offset += width
    return j.asarray(rows)


FEATURES = descriptors()


def init(seed):
    rng = np.random.default_rng(seed)

    def w(n, m, scale=1.0):
        return j.asarray(rng.normal(size=(n, m)) * (scale / np.sqrt(n)), j.float32)

    return {"p": w(FEATURES.shape[1], 32), "out": w(32, 1, 0.1), "v": w(19, 32), "value": w(32, 1)}


def scores(params):
    return (j.tanh(FEATURES @ params["p"]) @ params["out"])[:, 0]


def describe(visible, counts, mem, step):
    """No map, graph, latent ID, seed or future inventory is an input."""
    exact, sign = mem
    n = len(visible)
    idx = j.arange(n)
    value = visible[:, :, 3:].argmax(-1)
    stone = ((visible[:, :, :3] + 1) @ j.array([1.0, 3.0, 9.0])).astype(j.int32)
    effect = exact[idx[:, None], stone]
    stage = j.minimum(2, step // 60)
    c = value[:, :, None] * 4 + effect
    c = (c * 3 + sign[:, None, :]) * 3 + sign[:, None, j.arange(6) ^ 1]
    c = (c * 2 + (counts[:, None, :] > 1)) * 3 + stage
    bank = BASE + 3 * value + stage
    action = j.concatenate((c, bank[:, :, None]), 2).reshape(n, 21)
    action = j.concatenate((action, j.full((n, 1), BASE + 12 + stage)), axis=1)
    critic = j.concatenate(
        (visible[:, :, 3:].reshape(n, 12), counts / 3.0, j.full((n, 1), (150 - step) / 150.0)),
        axis=1,
    )
    return action, critic, stone


def record(mem, stone, color, delta):
    exact, sign = mem
    idx = j.arange(len(stone))
    # 0 means unobserved, 1 means decrease, 2 means increase, 3 means no change.
    code = j.where(delta == 0, 3, j.where(delta < 0, 1, 2))
    p = j.minimum(5, color)
    exact = exact.at[idx, stone, p].set(j.where(color < 6, code, exact[idx, stone, p]))
    sign = sign.at[idx, p].set(j.where((color < 6) & (delta != 0), code, sign[idx, p]))
    return exact, sign


def training_worlds(key, db):
    d = draw(key, db, B)
    # Uniformly choose one of the three allowed remainders for each graph.
    q = jax.random.randint(jax.random.fold_in(key, 123), (B,), 1, 4)
    d["m"] = 4 * (d["m"] // 4) + (q - d["g"]) % 4
    return d


def rollout(p, db, d, key, mode="play", forced=None):
    n = len(d["m"])
    idx = j.arange(n)
    v = db["view"][d["s"], d["r"]]
    latent = j.argsort(db["colors"][d["m"]])
    transitions = db["trans"][d["g"][:, None, None], j.arange(9)[None, :, None], latent[:, None, :]]
    empty = (j.zeros((n, 27, 6), j.int32), j.zeros((n, 6), j.int32))
    start = (empty, d["x"][:, 0], d["c"][:, 0], j.zeros(n, bool))
    logits = scores(p)

    def step(state, t):
        mem, st, ct, done = state
        k = t // 15
        first = t % 15 == 0
        st, ct = j.where(first, d["x"][:, k], st), j.where(first, d["c"][:, k], ct)
        done = done & ~first
        if mode == "reset":
            mem = tuple(j.where(first, 0, z) for z in mem)
        if mode == "swap":
            # Across trials rotate the remembered colors by one pair. This
            # preserves the amounts of evidence and opposite-color structure.
            mem = tuple(j.where(first, j.roll(z, 2, axis=-1), z) for z in mem)
        if mode == "blank":
            mem = empty
        choices = j.concatenate((ct > 0, j.ones((n, 1), bool)), axis=1)
        valid = ((st != 8)[:, :, None] & choices[:, None, :]).reshape(n, 21)
        active = ~done & valid.any(-1)
        valid = j.concatenate((valid & active[:, None], j.ones((n, 1), bool)), 1)
        if mode == "assay":
            actions = j.arange(22)
            permitted = (actions // 7 == t % 3) & (actions % 7 < 6) & (actions < 21)
            valid = valid & ((t >= 4) | permitted)
        ids, critic, stone = describe(v[idx[:, None], st], ct, mem, t)
        policy = j.where(valid, logits[ids], -1e8)
        a = jax.random.categorical(jax.random.fold_in(key, t), policy).astype(j.int32)
        if forced is not None:
            a = j.where(t < len(forced), forced[t], a)
        i, b = j.minimum(a // 7, 2), j.where(a == 21, 7, a % 7)
        old = st[idx, i]
        nxt = j.where(b == 6, 8, transitions[idx, old, j.minimum(b, 5)])
        nxt = j.where(a == 21, old, nxt)
        before = v[idx, old, 3:].argmax(-1)
        after = v[idx, nxt, 3:].argmax(-1)
        reward = j.where(b == 6, j.where(before == 3, 15, 2 * before - 3), 0).astype(j.float32)
        delta = j.where(b < 6, after - before, 2)
        mem = record(mem, stone[idx, i], b, delta)
        st = st.at[idx, i].set(nxt)
        ct = ct - one(b, 6, dtype=j.int32)
        return (mem, st, ct, done | (a == 21)), (ids, valid, active, a, critic, reward, delta)

    return jax.lax.scan(step, start, j.arange(150))[1]


def update(p, opt, key, db, tx):
    env, act = jax.random.split(key)
    ids, valid, active, a, x, rewards, _ = rollout(p, db, training_worlds(env, db), act)

    def predict(params):
        v = (j.tanh(x @ params["v"]) @ params["value"])[..., 0]
        logp = jax.nn.log_softmax(j.where(valid, scores(params)[ids], -1e8))
        return v, logp, j.take_along_axis(logp, a[..., None], axis=-1)[..., 0]

    v, _, lp = predict(p)

    def gae(state, data):
        boot, adv = state
        reward, val, use = data
        error = reward / 15.0 + 0.995 * boot - val
        adv = j.where(use, error + 0.995 * 0.95 * adv, adv)
        return (j.where(use, val, boot), adv), adv

    zero = j.zeros(B)
    _, adv = jax.lax.scan(gae, (zero, zero), (rewards, v, active), reverse=True)
    target = adv + v

    def avg(z):
        return (z * active).sum() / active.sum()

    norm = (adv - avg(adv)) / j.sqrt(avg((adv - avg(adv)) ** 2) + 1e-6)

    def loss(params):
        vn, logpi, ln = predict(params)
        ratio = j.exp(ln - lp)
        actor = -j.minimum(ratio * norm, j.clip(ratio, 0.8, 1.2) * norm)
        return avg(actor + 0.25 * (vn - target) ** 2 + 0.01 * (j.exp(logpi) * logpi).sum(-1))

    def epoch(state, _):
        p, opt = state
        grad = jax.grad(loss)(p)
        updates, opt = tx.update(grad, opt, p)
        return (optax.apply_updates(p, updates), opt), None

    return jax.lax.scan(epoch, (p, opt), None, length=3)[0], j.array(
        [rewards.sum() / B, active.sum() / B]
    )


def train(seed, steps):
    start = time.perf_counter()
    ROOT.mkdir(exist_ok=True, parents=True)
    db = load("tables")
    p = init(seed)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(0.01))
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
