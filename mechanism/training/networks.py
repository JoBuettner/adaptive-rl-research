"""Neural controls use only public observations in public topological role order."""

import jax
import jax.numpy as jnp
from flax import linen as nn


def features(o, entity=False):
    s = o.state
    batch, n = s.bits.shape
    rows = n // 5

    def split(x):
        return x.reshape(batch, rows, -1)

    predecessor = o.layout.ports[:, 4::5, 2]
    ready = (predecessor < 0) | (jnp.take_along_axis(s.bits, predecessor, axis=1) == 1)
    last = jax.nn.one_hot(s.previous, 3 * n + 1)
    global_obs = jnp.stack((s.steps / 10, s.resets / 2, last[:, -1]), -1)
    local = jnp.concatenate(
        [
            split(s.bits),
            split(s.damaged),
            split(o.layout.goal),
            split(last[:, :-1]),
            ready[..., None],
            jnp.broadcast_to(global_obs[:, None, :], (batch, rows, 3)),
        ],
        -1,
    )

    if not entity:
        return local
    # Public edges supply one message from the stage whose input is monitored.
    source = o.layout.ports[:, 3::5, 1] // 5
    neighbor = jnp.take_along_axis(local, source[..., None], axis=1)
    return jnp.concatenate((local, neighbor), -1)


class ActorCritic(nn.Module):
    agent: str
    width: int

    @nn.compact
    def __call__(self, h, x, mask):
        b = x.shape[0]
        if self.agent == "entity":
            tokens = jnp.tanh(nn.Dense(self.width)(x))
            h, context = nn.GRUCell(self.width)(h, tokens.mean(1))
            mixed = jnp.concatenate(
                (tokens, jnp.broadcast_to(context[:, None, :], tokens.shape)), -1
            )
            mixed = jnp.tanh(nn.Dense(self.width)(mixed))
            local = nn.Dense(15, kernel_init=nn.initializers.normal(0.01))(mixed)
            reset = nn.Dense(1, kernel_init=nn.initializers.normal(0.01))(context)
            logits = jnp.concatenate((local.reshape(b, -1), reset), -1)
            return h, jnp.where(mask, logits, -1e9), nn.Dense(1)(context).squeeze(-1)
        z = jnp.tanh(nn.Dense(self.width)(x.reshape(b, -1)))
        if self.agent == "gru":
            h, z = nn.GRUCell(self.width)(h, z)
        elif self.agent == "mlp":
            z = jnp.tanh(nn.Dense(self.width)(z))
        else:
            raise ValueError(self.agent)
        logits = nn.Dense(mask.shape[-1], kernel_init=nn.initializers.normal(0.01))(z)
        v = nn.Dense(1)(z).squeeze(-1)
        return h, jnp.where(mask, logits, -1e9), v
