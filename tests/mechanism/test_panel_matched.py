import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("run mechanism/setup.sh for the census") from None

from mechanism.panel import lessons as d
from mechanism.panel import opportunity as opp
from mechanism.panel.core import initialize, step
from mechanism.panel.play import play
from mechanism.panel.prior import Prior, deploy
from mechanism.panel.results import read
from mechanism.types import set_input, trigger


class Design(unittest.TestCase):
    def test_control_deadlines(self):
        fixed, sweep = opp.previous()
        rows = list(opp.orientation(6, 2, "01001", fixed, sweep))
        index = {r["budget"]: r for r in rows}
        for h in (5, 24):
            self.assertEqual(index[h]["fixed"], index[h]["upper"])
        self.assertGreater((index[15]["lower"] - index[15]["fixed"]) / d.SIZE, 0.15)
        self.assertEqual(index[5]["fixed"], 912)
        self.assertEqual(index[6]["upper"], 984)

    def test_short_solver_matches_unrestricted(self):
        p = Prior(d.path([1, 0]), anchors=2)
        targets = p.targets((0, 2))
        exact = opp.continuation.planner(p, targets, 10)(p.all)[0]
        self.assertEqual(
            opp.short_curve(p, targets, 10), {i: exact[i] for i in range(3, 11)}
        )

    def test_aggregate_curves(self):
        root = Path("results/baselines")
        rows = read(root / "layouts.csv")
        for r in rows:
            for k in (
                "labels",
                "anchors",
                "budget",
                "draws",
                "fixed",
                "greedy",
                "lower",
                "upper",
            ):
                r[k] = int(r[k])
            self.assertTrue(r["fixed"] <= r["lower"] <= r["upper"] <= r["draws"])
        result = [{k: str(v) for k, v in r.items()} for r in opp.summarize(rows)]
        self.assertEqual(result, read(root / "curves.csv"))
        self.assertEqual(len(result), 144)

    def test_hidden_assignments_and_hardware(self):
        train, test = d.partition()
        self.assertEqual(len(test), 512)
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(d.SIZE))
        table = d.tables()
        for i in range(32):
            self.assertEqual(len(np.unique(table[i] >> 2)), d.SIZE)
            for j in (int(train[17 * i]), int(test[11 * i])):
                t = d.trial(i, j, 26)
                self.assertEqual(table[i, j] & 3, 2 * t.settings[0] + t.settings[-1])
                s = initialize(t)
                for xy in (0, 1, 3, 2):
                    for axis, v in enumerate(divmod(xy, 2)):
                        if s.machine.bits[axis] != v:
                            s = step(t, s, set_input(axis, v))[0]
                    for sensor in range(5):
                        s = step(t, s, trigger(2 + sensor))[0]
                        q = 4 * sensor + xy
                        self.assertEqual(s.last_reading, (table[i, j] >> (q + 2)) & 1)

    def test_audit_rejects_leak(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            d.audit(np.array([0, 1]), np.array([[20], [21]]), 5, fixed=False)
        seq = np.array([[0, 1, 20], [0, 4, 21]])
        with self.assertRaisesRegex(ValueError, "branched"):
            d.audit(np.array([0, 5]), seq, 9, fixed=True)
        self.assertEqual(d.audit(np.array([0, 5]), seq, 9, fixed=False)[0], 2)

    @unittest.skipUnless(shutil.which("g++"), "optional native teacher")
    def test_teacher_matches_independent_census(self):
        i = 10
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "teacher"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "mechanism/panel/teacher.cpp",
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            data = d.tables()[i]
            traces = np.full((d.SIZE, d.LIMIT), -1)
            for j, seq in d.adaptive(exe, data):
                traces[j, : len(seq)] = seq
            count, _ = d.audit(data, traces, 15, fixed=False)
            expected = next(
                int(r["wins"])
                for r in read(d.DATA / "frontier/replay.csv")
                if r["method"] == "adaptive" and int(r["orientation"], 2) == i
            )
            self.assertEqual(count, expected)


try:
    import flax
except ImportError:
    flax = None


@unittest.skipIf(flax is None, "run mechanism/setup.sh for JAX")
class Learned(unittest.TestCase):
    def test_planner_invariance_and_costs(self):
        import jax.numpy as jnp

        from mechanism.panel import matched as m
        from mechanism.panel.fit_matched import create

        s = m.initial(jnp.array([3, 3]), jnp.array([5, 5]))
        a = m.advance(s, jnp.array([1, 1]), jnp.array([0, 1]))
        self.assertEqual(a.left.tolist(), [3, 3])
        self.assertEqual(a.lit.tolist(), [0, 2])
        queries, answers = m.feasible(a)
        self.assertEqual(np.flatnonzero(queries[0]).tolist(), [5, 9, 13, 17])
        self.assertTrue(answers.all())
        for arm in ("fixed", "adaptive"):
            model = create(arm, 7)
            logits, ans, _, _ = model.apply_fn({"params": model.params}, a)
            self.assertEqual(np.array_equal(logits[0], logits[1]), arm == "fixed")
            self.assertFalse(np.array_equal(ans[0], ans[1]))

    def test_prior_decoder(self):
        import jax.numpy as jnp

        from mechanism.panel import matched as m

        i = jnp.arange(32)
        s = m.initial(i, jnp.full_like(i, 5))
        table = d.tables().astype(np.int32)
        readings = jnp.array((table[:, 74] >> 2) & 1)
        s = m.advance(s, jnp.zeros_like(i), readings)
        s = m.advance(s, jnp.full_like(i, 16), jnp.array((table[:, 74] >> 18) & 1))
        answers = m.ideal(s, jnp.array(table))
        for idx, a in enumerate(answers.tolist()):
            prior, targets = d.public(idx)
            b = prior.all
            for q in (0, 16):
                yes = b & prior.queries[q]
                b = yes if (table[idx, 74] >> (q + 2)) & 1 else b ^ yes
            self.assertEqual(a, d.Q - deploy(b, targets, 0, 3)[1])

    def test_device_vs_scalar_and_donor(self):
        from mechanism.panel import matched as m
        from mechanism.panel.fit_matched import create
        from mechanism.panel.score_matched import evaluate, physical

        table = d.tables().astype(np.int32)
        i = np.arange(32, dtype=np.int32)
        j = np.arange(32, dtype=np.int32) * 40
        for arm in ("fixed", "adaptive"):
            params = create(arm, 87).params
            adaptive = arm == "adaptive"
            result = evaluate(params, table, i, j, 15, adaptive=adaptive)
            intervention = evaluate(
                params, table, i, j, 15, adaptive=adaptive, donor=table[i, j + 17]
            )
            self.assertEqual(
                np.array_equal(result["trace"], intervention["trace"]), not adaptive
            )
            for r, seq in enumerate(np.asarray(result["trace"])):
                t = d.trial(r, int(j[r]), 15)
                events = play(t, m.controller, params=params, adaptive=adaptive)
                self.assertEqual(list(physical(seq)), [e.action for e in events])
                self.assertEqual(events[-1].reward, result["win"][r])
                self.assertEqual(len(events), result["steps"][r])
                ideal = play(
                    t, m.controller, params=params, adaptive=adaptive, decoder="ideal"
                )
                self.assertEqual(ideal[-1].reward, result["ideal"][r])

    def test_training_repeatable_and_checkpoint(self):
        import jax

        from mechanism.panel.fit_matched import actor, fit, load

        table = d.tables().astype(np.int32)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for run in ("one", "two"):
                fit("fixed", 121, folder / run, table, None, batch=8, updates=2)
            loc = folder / "one" / "fixed-121"
            meta, params = load(loc)
            self.assertEqual(meta["updates"], 2)
            self.assertTrue(all(np.isfinite(v).all() for v in jax.tree.leaves(params)))
            self.assertEqual(
                (loc / "params.msgpack").read_bytes(),
                (folder / "two" / "fixed-121" / "params.msgpack").read_bytes(),
            )
            self.assertLessEqual(len(play(d.trial(4, 86, 15), actor(loc))), 15)

    def test_supplied_plans_use_only_actual_observations(self):
        from mechanism.panel import matched
        from mechanism.panel.fit_matched import create
        from mechanism.panel.score_matched import evaluate, physical

        params = create("decoder", 77).params
        table = d.tables().astype(np.int32)
        index = np.arange(32, dtype=np.int32)
        rows = [
            r for r in read(d.DATA / "frontier/bounds.csv") if int(r["budget"]) == 15
        ]
        scripts = {
            int(r["orientation"], 2): tuple(map(int, r["script"].split())) for r in rows
        }
        teacher = np.full((32, d.LIMIT), -1, dtype=np.int8)
        for i in range(32):
            seq = list(d.fixed_trace(i, 15, scripts[i], int(table[i, i])))
            teacher[i, : len(seq)] = seq
        result = evaluate(
            params, table, index, index, 15, adaptive=False, supply=True, demo=teacher
        )
        for i in range(32):
            events = play(
                d.trial(i, i, 15),
                matched.controller,
                params=params,
                adaptive=False,
                script=scripts[i],
            )
            self.assertEqual(
                [e.action for e in events], list(physical(result["trace"][i]))
            )
            self.assertEqual(events[-1].reward, result["win"][i])


class TranscriptChecks(unittest.TestCase):
    def test_lookup_and_first_missing_prefix(self):
        from mechanism.panel.transcripts import consult, memorize

        words = np.array([0, 5])
        seq = np.array([[0, 20], [0, 21]])
        lookup, steps = memorize(words, seq)
        self.assertEqual(steps, 5)
        self.assertTrue(consult(0, 5, 5, lookup)[0])
        del lookup[((0, 1),)]
        win, _, known, steps, reads = consult(0, 5, 5, lookup)
        self.assertEqual((win, known, steps, reads), (False, False, 2, 1))

    def test_masks_and_nested_end_point(self):
        root = Path("results/baselines")
        rows = read(root / "transcripts.csv")
        for r in rows:
            for k in ("known", "ideal", "teacher", "win"):
                self.assertEqual(
                    int(r[k + "_mask"], 16).bit_count(),
                    int(r["wins" if k == "win" else k]),
                )
        for row in read(root / "exposure.csv"):
            if row["count"] == "2048":
                group = [
                    r
                    for r in rows
                    if r["budget"] == "15" and r["planner"] == row["planner"]
                ]
                self.assertEqual(sum(int(r["wins"]) for r in group), int(row["wins"]))


@unittest.skipIf(flax is None, "run mechanism/setup.sh for the fit metadata")
class RecordedStudy(unittest.TestCase):
    def test_paired_contrasts(self):
        from mechanism.panel.baseline_results import effects

        root = Path("results/baselines")
        results = read(root / "effects.csv")
        for recorded, computed in zip(results, effects(root), strict=True):
            for k, v in computed.items():
                if isinstance(v, str):
                    self.assertEqual(v, recorded[k])
                else:
                    self.assertAlmostEqual(v, float(recorded[k]))
        with np.load(root / "paired.npz") as packed:
            for r in read(root / "scores.csv"):
                for k in ("win", "ideal", "donor_win", "donor_ideal"):
                    if r[k]:
                        key = f"{r['arm']}-{r['seed']}-{r['budget']}-{k}"
                        self.assertEqual(np.unpackbits(packed[key]).mean(), float(r[k]))
                if not r["arm"].startswith("adaptive"):
                    self.assertEqual(float(r["branching"]), 0)

    def test_branching_allows_stopping(self):
        from mechanism.panel.baseline_results import branching

        traces = np.array([[[0, 4, 20], [0, 21, -1], [0, 5, 21], [20, -1, -1]]])
        self.assertEqual(branching(traces), 0.25)
