"""OOD-2 (docs/ood2-spec.md): coefficient halves, the re-split of Hard2's cases, the shifted pool and the selection.
Needs the bench secret and Hard2's sealed selection (evaluator_private); skipped without them."""
import random
import unittest

from pde_rsi.bench import noise_level  # noqa: F401
from pde_rsi.bench import ood2 as O
from pde_rsi.bench.splits import HARD2

AVAILABLE = (HARD2/"selection.json").exists()


class HalfTests(unittest.TestCase):
    def test_midpoints(self):
        self.assertEqual(O.half("tex", "1c", 0.94), "low")  # geometric middle of 0.3-3 is 0.949
        self.assertEqual(O.half("tex", "1c", 0.96), "high")
        self.assertEqual(O.half("tex", "5", 0.54), "low")  # arithmetic middle of 0.1-1 is 0.55
        self.assertEqual(O.half("tex", "3b", 0.0), "low")
        self.assertEqual(O.coefficient("tex", "3b", {"v": -0.6, "D": 0.01}), 60.0)  # the Péclet number |v|/D


@unittest.skipUnless(AVAILABLE, "needs the sealed Hard2 selection")
class SealedTests(unittest.TestCase):
    def test_coins_are_fixed(self):
        for track in O.TRACKS:
            for template in O.MAIN[track]:
                coin = O.held_out_half(track, template)
                self.assertIn(coin, ("low", "high"))
                self.assertEqual(coin, O.held_out_half(track, template))
                self.assertNotEqual(coin, O.training_half(track, template))

    def test_resplit_keeps_hard2_and_trains_on_one_half(self):
        splits, seen = O.resplit()
        hard2 = sorted(s for parts in O.hard2_selection()["splits"].values() for v in parts.values() for s in v)
        self.assertEqual(sorted(s for parts in splits.values() for v in parts.values() for s in v), hard2)
        for track, parts in splits.items():
            for source in parts["train"]+parts["val"]:
                template = O.template_of(source)
                self.assertEqual(O.source_half(source), O.training_half(track, template))
        self.assertEqual(len(seen), 24)

    def test_pool_lies_in_the_held_out_half(self):
        for track in ("tex", "ext"):
            sources = O.pool_sources(track)
            self.assertEqual(len(sources), O.POOL_PER_TEMPLATE*len({O.template_of(s) for s in sources}))
            for source in sources:
                self.assertEqual(O.source_half(source), O.held_out_half(track, O.template_of(source)))

    def test_selection_takes_the_hardest_pool_cases(self):
        pool = [s for track in O.TRACKS for s in O.pool_sources(track)]
        r = random.Random(0)
        rows = {s: {"passes": r.randint(0, 4), "mean_error": r.random()} for s in pool}
        value = O.selection(rows)
        self.assertEqual((value["cases"], value["complete"], value["noise_fraction"]), (300, True, 0.0))
        shifted = value["test_groups"]["shifted"]
        self.assertEqual(len(shifted), O.SHIFTED)
        worst_kept = max((rows[s]["passes"], -rows[s]["mean_error"]) for s in shifted)
        best_left = min((rows[s]["passes"], -rows[s]["mean_error"]) for s in pool if s not in shifted)
        self.assertLessEqual(worst_kept, best_left)
        every = [s for parts in value["splits"].values() for v in parts.values() for s in v]
        self.assertEqual(len(every), len(set(every)))


if __name__ == "__main__":
    unittest.main()
