"""Concurrent benchmark runs must never reuse one another's metering ledgers."""

import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from pde_rsi.storage import PROJECT_ROOT


class LauncherTests(unittest.TestCase):
    def test_same_leaf_names_get_separate_meters_despite_existing_audit_directories(self):
        spec = importlib.util.spec_from_file_location("bench_launcher_test", PROJECT_ROOT/"scripts/bench.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        meters = []
        class Proxy:
            def __init__(self, meter, token):
                self.url = "http://127.0.0.1:9999"
                meters.append(meter)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            root = Path(temporary)
            secret = root/"fake-key"
            secret.write_text("test-credential")
            # Simulate a stale directory from an earlier run with the same leaf name.
            (root/".runtime/tmp").mkdir(parents=True)
            old = root/".runtime/tmp/bench-meter-tex"
            old.mkdir()
            (old/"rsi_ledger.jsonl").write_text("preserve old audit")
            args = types.SimpleNamespace(entrant="pde-rsi-v3", model="opus55", track="tex", cores="1,2", variant="full")
            with patch.object(bench, "PROJECT_ROOT", root), patch.object(bench, "SECRET", secret), \
                 patch.object(bench, "MeteringProxy", Proxy), \
                 patch.object(bench.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)):
                for parent in ("seed1", "seed2"):
                    output = root/parent/"tex"
                    self.assertEqual(bench.run_harness(args, output), 0)
                    self.assertEqual(json.loads((output/"rsi/metered_usage.json").read_text())["calls"], 0)
            self.assertEqual(len({m.ledger.parent for m in meters}), 2)
            self.assertEqual(len({m.ledger for m in meters}), 4)
            self.assertEqual((old/"rsi_ledger.jsonl").read_text(), "preserve old audit")
            for directory in {m.ledger.parent for m in meters}:
                directory.rmdir()

    def test_primary_report_excludes_preserved_diagnostic_trajectories(self):
        from pde_rsi.harness_trials import TRIAL_RULE_VERSION, LEGACY_TRIAL_RULE_VERSION
        spec = importlib.util.spec_from_file_location("bench_report_rule_test", PROJECT_ROOT/"scripts/bench.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            root = Path(temporary)
            runs = []
            for name, version in (("legacy", LEGACY_TRIAL_RULE_VERSION), ("corrected", TRIAL_RULE_VERSION)):
                run = root/"runs"/name;part = run/"tex";part.mkdir(parents=True)
                score = {"track": "tex", "model": "opus55", "entrant": "pde-rsi-v3",
                         "harness_trial_rule_version": version, "arms": {"rsi": {
                         "hidden_pass_rate": 0.5, "validation_pass_rate": 0.5, "dev_test_gap": 0.0,
                         "rounds": 2, "metered_usage": {"calls": 3}, "cost_usd": 1.0}}}
                (part/"bench_score.json").write_text(json.dumps(score))
                if name == "legacy":(run/"diagnostic_run.json").write_text('{}')
                runs.append(str(run))
            with patch.object(bench, "PROJECT_ROOT", root):
                bench.report(types.SimpleNamespace(runs=runs, include_diagnostics=False))
                rows = json.loads((root/"reports/bench-v1/results.json").read_text())
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["harness_trial_rule_version"], TRIAL_RULE_VERSION)
                bench.report(types.SimpleNamespace(runs=runs, include_diagnostics=True))
                self.assertEqual(len(json.loads((root/"reports/bench-v1/results.json").read_text())), 2)


if __name__ == "__main__":
    unittest.main()
