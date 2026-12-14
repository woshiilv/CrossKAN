"""Offline tests of the archived forecasting protocol."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from benchmark import metrics, parts, windows, TARGETS
from neural import model_factory, SEEDS
from search import optimize


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2000-01-01", periods=720, freq="h")
        self.data = pd.DataFrame({"a": np.arange(720, dtype=float), "b": 1.}, index=index)

    def test_splits(self):
        partitions = parts(self.data)
        self.assertEqual(list(map(len, partitions)), [504, 72, 144])
        for part in partitions:
            x, y, origins = windows(part, "a", ["b"])
            self.assertEqual(x.shape, (len(part)-27, 24, 2))
            np.testing.assert_array_equal(y, x[:, -1, -1, None] + np.arange(1, 5))
            self.assertEqual(origins[0], part.index[23])
            self.assertEqual(origins[-1], part.index[-5])

    def test_missing_labels_and_inputs(self):
        part = self.data.iloc[:28].copy()
        part.iloc[3:6, 1] = np.nan
        self.assertEqual(len(windows(part, "a", ["b"])[0]), 1)
        part.iloc[6, 1] = np.nan
        self.assertEqual(len(windows(part, "a", ["b"])[0]), 0)
        part.iloc[:, 1] = 1.
        part.iloc[25, 0] = np.nan
        self.assertEqual(len(windows(part, "a", ["b"])[0]), 0)

    def test_nonzero_denominators(self):
        stats = metrics(np.array([0., 2.]), np.array([3., 1.]))
        self.assertEqual(stats["MAPE_nonzero"], 50.)
        self.assertEqual(stats["nonzero_n"], 1)
        self.assertIsNone(metrics(np.zeros(2), np.ones(2))["MAPE_nonzero"])

    def test_fixed_forecast(self):
        model = model_factory(Path(__file__).parent / "source", "M5", 4, 64, 100).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 63491)
        with torch.inference_mode():
            pred = model.forecast(torch.ones(2, 24, 4))
        self.assertEqual(tuple(pred.shape), (2, 4, 1))
        torch.testing.assert_close(pred, torch.ones_like(pred))

    def test_ala_ledger(self):
        ledger = []
        def objective(v):
            ledger.append(float(v @ v))
            return ledger[-1]
        best = optimize(objective, 42, 23, "ALA")
        self.assertEqual(len(ledger), 23)
        self.assertEqual(best["best_validation_mse"], min(ledger))

    def test_weather_parameters(self):
        configs = json.loads(Path(__file__).with_name("parameters.json").read_text())
        self.assertEqual(len(configs), 510)
        for target in TARGETS:
            for seed in SEEDS:
                subset = [v for k, v in configs.items()
                          if k.startswith(target + "/") and k.endswith("/" + str(seed))]
                self.assertEqual(len(subset), 17)
                self.assertTrue(all(set(v) == {"arm", "d", "w", "lr"} for v in subset))


if __name__ == "__main__":
    unittest.main()
