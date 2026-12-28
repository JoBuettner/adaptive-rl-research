"""Manual inspector with optional hidden rules and stepwise replay."""

import argparse
import tomllib
from pathlib import Path

from mechanism.examples import EXAMPLES, REPLAYS
from mechanism.generator import Config, generate
from mechanism.reference.simulator import initialize, observe, step
from mechanism.study import play


def inspect(world, replay=(), privileged=False, auto=False):
    history = [initialize(world)]
    while True:
        s = history[-1]
        o = observe(world, s)
        print(
            f"\n{len(history) - 1} steps used, {s.steps} left, {s.resets} resets left"
        )
        for i, (k, ports, g) in enumerate(zip(o.kinds, o.ports, o.goal)):
            detail = ""
            if privileged and ports:
                r = world.rules[i]
                detail = f" {r.op.name} {r.required} lockout={r.lockout}"
            print(
                i,
                k.name,
                "locked" if s.damaged[i] else s.bits[i],
                ports,
                "" if g < 0 else f"target={g}",
                detail,
            )
        if s.terminal or not s.steps:
            print("Success" if s.terminal else "Timeout")
            if auto:
                break
        legal = [i for i, ok in enumerate(o.mask) if ok]
        hint = replay[len(history) - 1] if len(history) <= len(replay) else None
        if auto:
            if hint is None:
                break
            cmd = str(hint)
        else:
            print("Actions", legal, "SET(i,b)=3*i+b, TRIGGER(i)=3*i+2, RESET=3*n")
            cmd = input(
                f"action / back / quit / enter for replay {hint}> "
            ).strip() or str(hint)
        if cmd == "quit":
            return
        if cmd == "back" and len(history) > 1:
            history.pop()
        elif cmd.isdigit() and int(cmd) in legal:
            print("action", cmd)
            history.append(step(world, s, int(cmd))[0])
        elif auto:
            raise ValueError("invalid replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--example", choices=EXAMPLES, default="recovery")
    p.add_argument("--privileged", action="store_true")
    p.add_argument("--auto", action="store_true")
    p.add_argument("--config", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="adaptive")
    a = p.parse_args()
    if a.config:
        cfg = Config(**tomllib.loads(a.config.read_text()))
        case = generate(cfg, a.seed)
        if a.policy == "oracle" and not a.privileged:
            p.error("oracle replay requires --privileged")
        trace = play(case.world, a.policy, 0, case.witness)[3]
        inspect(case.world, trace, a.privileged, a.auto)
    else:
        inspect(EXAMPLES[a.example](), REPLAYS[a.example], a.privileged, a.auto)
