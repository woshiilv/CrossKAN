"""Run the research training loop on deterministic, artificial hourly signals."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import benchmark as bm
import neural
from search import optimize


def generate(folder):
    """Make an isolated experiment root with no dependency on real meter files."""
    t = np.arange(24 * 30)
    daily = np.sin(2 * np.pi * t / 24)
    weekly = np.cos(2 * np.pi * t / 168)
    noise = np.random.default_rng(42).normal(size=(3, len(t)))
    table = pd.DataFrame({
        "timestamp": pd.date_range("2000-01-01", periods=len(t), freq="h"),
        "electricity": 45 + 8 * daily + 3 * weekly + noise[0],
        "hotwater": 12 - 2 * daily + weekly + noise[1],
        "chilledwater": 17 + 4 * daily + noise[2],
    })
    (folder / "inputs").mkdir()
    table.to_csv(folder / "inputs" / "synthetic.csv", index=False)


def run(use_tca=False, use_ala=False):
    torch.set_num_threads(1)
    target = "electricity"
    selected = ["hour_sin", "hotwater", "chilledwater"]
    device = torch.device("cpu")
    source = Path(__file__).resolve().parent / "source"
    # Redirect only the CSV directory. No model or data processing function is replaced.
    with TemporaryDirectory() as tmp, patch.object(bm, "ROOT", Path(tmp)):
        generate(Path(tmp))
        train, valid, test = bm.parts(bm.read("synthetic"))
        if use_tca:
            from screen import mine_function, screen
            features = [c for c in train if c != target]
            scores = screen(train[features].ffill(limit=3).to_numpy()[:-1],
                            train[target].to_numpy()[1:], mine_function())
            scores["feature"] = features
            selected = scores.sort_values(["score", "feature"], ascending=[False, True]).feature[:3].tolist()
        config = dict(learning_rate=0.0001, dimension=64, width=100)
        if use_ala:
            tuning, _, scale = neural.split_arrays("synthetic", target, selected, False)

            def objective(candidate):
                lr, dim, width = candidate
                _, history = neural.fit(source, "M5", tuning, 42, float(lr), round(dim),
                                        round(width), 1, device)
                return history["val_mse_standardized"] * scale ** 2

            config = optimize(objective, 42, 20, "ALA")
        arrays, mean, scale = neural.split_arrays("synthetic", target, selected, True)
    for part, (x, _, origins, y) in zip((train, valid, test), arrays):
        assert x.shape == (len(part) - 27, 24, 4)
        assert y.shape == (len(x), 4)
        assert origins[0] == part.index[23] and origins[-1] == part.index[-5]
    model, info = neural.fit(source, "M5", arrays, 42, config["learning_rate"],
                             config["dimension"], config["width"], 1, device)
    with torch.inference_mode():
        forecast = model.forecast(arrays[2][0])[:, :, 0].numpy() * scale + mean
    assert np.isfinite(forecast).all() and forecast.shape == y.shape
    return dict(data="synthetic", screening="TCA" if use_tca else "preset",
                features=selected, search_evaluations=20 if use_ala else 0,
                configuration=config, parameters=info["params"], test_origins=len(y),
                **bm.metrics(y, forecast))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tca", action="store_true", help="Use training-only screening (requires libmine and SHAP)")
    parser.add_argument("--ala", action="store_true", help="Use 20 trial fits for a short validation-only ALA search")
    args = parser.parse_args()
    print(json.dumps(run(args.tca, args.ala), indent=2, allow_nan=False))
