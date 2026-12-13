"""RSI-PDEbench noise-level fix: with the switch, no case view, task text, or solver problem carries noise_std."""

import os
import unittest
from unittest.mock import patch

from pde_rsi.bench import noise_level


class NoiseLevelTests(unittest.TestCase):
    def test_views_keep_the_noise_level_unless_it_is_hidden(self):
        view = {"case_id": "c", "n_data": 256, "noise_std": 0.3}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(noise_level.ENV, None)
            self.assertEqual(noise_level.view(view), view)
        with patch.dict(os.environ, {noise_level.ENV: "1"}):
            self.assertEqual(noise_level.view(view), {"case_id": "c", "n_data": 256})
            self.assertIn("noise_std", view)  # the case's own record is not changed

    def test_every_task_text_is_rewritten_when_hidden(self):
        from pde_rsi.inventory import InventoryProtocol, PROGRAM_KEY as inventory_key
        from pde_rsi.pdebench import NOISE_FRACTION, PDEBenchProtocol, PROGRAM_KEY as pdebench_key
        from pde_rsi.pdebench_ext import PDEBenchExtProtocol, PROGRAM_KEY as ext_key
        protocols = ((PDEBenchProtocol(NOISE_FRACTION, modular=True), pdebench_key),
                     (PDEBenchProtocol(NOISE_FRACTION, modular=False), pdebench_key),
                     (PDEBenchExtProtocol(modular=True), ext_key), (InventoryProtocol(modular=True), inventory_key))
        os.environ.pop(noise_level.ENV, None)
        for protocol, key in protocols:
            self.assertIn("noise_std", protocol.contract((key,)))
        with patch.dict(os.environ, {noise_level.ENV: "1"}):
            for protocol, key in protocols:
                text = protocol.contract((key,))
                self.assertNotIn("noise_std", text)
                self.assertIn("standard deviation is not given", text)

    def test_an_unknown_mention_is_refused_rather_than_leaked(self):
        with patch.dict(os.environ, {noise_level.ENV: "1"}):
            with self.assertRaises(RuntimeError):
                noise_level.text("use problem.noise_std to weight residuals")


if __name__ == "__main__":
    unittest.main()
