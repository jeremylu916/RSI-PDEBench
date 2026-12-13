"""OOD-2 revised (docs/ood2r-spec.md): old Hard's cases kept and posed as old Hard posed them, the replaced training
and validation cases, the pools and the selection. Needs the bench secret and OOD-2's sealed pool (evaluator_private);
skipped without them."""
import random
import unittest

from pde_rsi.bench import noise_level  # noqa: F401
from pde_rsi.bench import ood2 as O
from pde_rsi.bench import ood2r as R
from pde_rsi.bench import splits as S

AVAILABLE = (O.OOD2/"selection.json").exists()


class HalfTests(unittest.TestCase):
    def test_added_coefficients(self):
        self.assertEqual(R.half("tex", "10", 0.82), "low")  # arithmetic middle of 0.3-1.35 is 0.825
        self.assertEqual(R.half("tex", "11", 0.58), "high")  # of 0.2-0.95, 0.575
        self.assertEqual(R.half("inventory", "burgers2d", 0.89), "low")  # of 0.75-1.05, 0.9
        self.assertEqual(R.coefficient("inventory", "burgers2d", {"cx": 1.0, "cy": 0.5}), 1.0)
        self.assertEqual(R.half("tex", "1c", 0.96), O.half("tex", "1c", 0.96))  # OOD-2's halves otherwise


@unittest.skipUnless(AVAILABLE, "needs OOD-2's sealed pool")
class SealedTests(unittest.TestCase):
    def test_old_hard_test_unchanged_and_training_on_one_half(self):
        splits, seen, replacements = R.build()
        hard = R.old_hard()
        for track in R.TRACKS:
            self.assertEqual(sorted(splits[track]["test"]), sorted(hard[track]["test"]))
            for split in ("train", "val"):
                self.assertEqual(len(splits[track][split]), len(hard[track][split]))
                for source in splits[track][split]:
                    template = R.template_of(source)
                    self.assertEqual(R.source_half(source), O.training_half(track, template))
        self.assertEqual((len(seen), len(replacements)), (27, 28))
        for old, new in replacements.items():
            self.assertTrue(old.startswith("x-") and new.startswith("o2-"))
            self.assertEqual((O.track_of(old), R.template_of(old)), (O.track_of(new), R.template_of(new)))

    def test_old_hard_cases_keep_old_hard_task_ids(self):
        source = R.old_hard()["inventory"]["test"][0]
        self.assertEqual(S.variant_task_id("ood2r", "inventory", "test", source),
                         S.variant_task_id("hard", "inventory", "test", source))
        new = next(iter(R.build()[2].values()))
        self.assertNotEqual(S.variant_task_id("ood2r", "tex", "train", new),
                            S.variant_task_id("ood2", "tex", "train", new))

    def test_pools_are_ood2s_where_it_pooled_and_never_meet_the_replacements(self):
        covered = {}
        for track in R.TRACKS:
            for source in O.pool_sources(track):
                covered.setdefault((track, O.template_of(source)), []).append(source)
        _, seen, replacements = R.build()
        for track, template in seen:
            pool = R.pool(track, template)
            self.assertEqual(len(pool), O.POOL_PER_TEMPLATE)
            for source in pool:
                self.assertEqual(R.source_half(source), O.held_out_half(track, template))
            if (track, template) in covered:
                self.assertEqual(pool, tuple(covered[(track, template)]))
        self.assertEqual(sum((t, k) not in covered for t, k in seen), 5)
        pools = {s for track in R.TRACKS for s in R.pool_sources(track)}
        self.assertFalse(pools & set(replacements.values()))

    def test_selection_takes_five_hardest_per_template(self):
        pools = [s for track in R.TRACKS for s in R.pool_sources(track)]
        r = random.Random(0)
        rows = {s: {"passes": r.randint(0, 4), "mean_error": r.random()} for s in pools}
        value = R.selection(rows)
        self.assertEqual((value["cases"], value["noise_fraction"]), (200+28-28+27*5, 0.01))
        shifted = value["test_groups"]["shifted"]
        self.assertEqual((len(shifted), len(value["test_groups"]["old_hard"])), (135, 151))
        for track, template in R.build()[1]:
            pool = R.pool(track, template)
            kept = [s for s in pool if s in shifted]
            self.assertEqual(len(kept), 5)
            worst_kept = max((rows[s]["passes"], -rows[s]["mean_error"]) for s in kept)
            best_left = min((rows[s]["passes"], -rows[s]["mean_error"]) for s in pool if s not in kept)
            self.assertLessEqual(worst_kept, best_left)
        every = [s for parts in value["splits"].values() for v in parts.values() for s in v]
        self.assertEqual(len(every), len(set(every)))


if __name__ == "__main__":
    unittest.main()
