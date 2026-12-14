# CrossKAN for multi-energy load forecasting

Research code for forecasting four hours of electricity, hot-water or chilled-water demand from 24 hours of observations. This repository contains the model, feature screening, validation search, training, prediction, comparison models and statistical evaluation. The code runs without a private service.

| Goal | Inputs | Compute |
|---|---|---|
| Check the implementation | Generated signals only | CPU |
| Run a public-data experiment | Three pinned BDG2 meters | CPU or CUDA |
| Run the six-task benchmark | BDG2 and an authorized campus extract | Linux and CUDA |
| Run paired weather sensitivity | Campus extract and aligned hourly weather | CPU screening and CUDA training |

## Software authors

1. Jianning Yan ([@woshiilv](https://github.com/woshiilv))
2. Zihao Lv ([@Remus-cloud](https://github.com/Remus-cloud))
3. Fuzhao Hou ([@HFZ-1423](https://github.com/HFZ-1423))

For software citations, use the author order in [CITATION.cff](CITATION.cff).

## Start with an offline example

Use a clean Python 3.13 environment. Run the following commands from the repository root on macOS or Linux. The two Python commands after installation require no network access or meter files.

~~~sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cd experiment
python -m unittest -v test_protocol
python demo.py
~~~

The demo generates 720 synthetic hours in a temporary directory. It trains the fixed CrossKAN configuration for one epoch with three preset predictors and reports scores for 117 test origins. Expect 63,491 trainable parameters. The scores describe only the synthetic example.

## Enable feature screening and comparisons

Return to the repository root with the virtual environment active. The extra dependencies are needed for the full tests. MEALPY 3.0.3 declares a NumPy upper bound below the study environment's version. Use the separate installation below in this isolated environment. A dependency checker may still report the version conflict.

~~~sh
python -m pip install -r requirements-research.txt
python -m pip install --no-deps mealpy==3.0.3 porcupy==0.2.0
cd experiment
python smoke.py
python demo.py --tca --ala
~~~

The smoke test checks M1–M6 and eight comparison models. It runs each of six optimizers for 300 evaluations on a synthetic objective. The second example uses the training-only feature ranking and a short 20-evaluation ALA search. Its one-epoch fits keep the example small. Study searches use a 300-evaluation budget.

Screening requires a C compiler named `cc`. The script retrieves `mine.c` and `mine.h` from minepy 1.2.6, checks both SHA-256 digests and builds a temporary library. For offline use, set `CROSSKAN_LIBMINE_DIR` to a directory with the two matching files. Both paths enforce the same hashes.

## Run the public BDG2 example

Use a fresh experiment directory with the research dependencies. Run these commands inside `experiment/`. The first command downloads potentially large meter tables from the [pinned BDG2 revision](https://github.com/buds-lab/building-data-genome-project-2/tree/9b97ccbe90096aff42ed4fd6493bf7ae692d7118). It extracts only the three meters for building `Fox_lodging_Stephen` and checks the reconstructed CSV digest.

~~~sh
python public_fox.py
python check_inputs.py BDG2
python fox_screen.py
python neural.py --source source --dataset BDG2 --target electricity --arm M5 --seed 42 --device cpu --epochs 50
~~~

For a short run, set `--epochs 1`. A cached input option is described in [the protocol](docs/protocol.md). Scores are written to `output/neural/BDG2_electricity_M5_s42_e50/metrics.json` for the 50-epoch cap. The output directory also contains test labels, predictions and model weights. Keep generated files private.

## Scope and provenance

- [Protocol, method map and full benchmark commands](docs/protocol.md)
- [Archived software environments](docs/environments.json) and [release checks](docs/checks.md)
- [Third-party acknowledgements](THIRD_PARTY.md), [rights](RIGHTS.md) and [BDG2 dataset citation](https://doi.org/10.1038/s41597-020-00712-x)

No measured loads, weather observations, fitted weights, per-origin outputs, deployment tools or manuscripts are distributed. An independent user can run the synthetic and BDG2 workflows. The campus and paired-weather experiments require additional inputs. Availability of the software does not establish permission to share those inputs.

To verify a fresh extraction, run `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux at the repository root. The manifest covers every distributed file except itself.
