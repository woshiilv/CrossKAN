# Experiment protocol

All commands below assume the research dependencies and the working directory `experiment/`. Use an independent checkout for each workflow. Generated results and search journals are reused by some programs. Mixing old results with new inputs can invalidate a comparison.

## Data contract

The two input names are `inputs/BDG2.csv` and `inputs/ASU.csv`. Each CSV has columns `timestamp,electricity,hotwater,chilledwater` in that order. Use unique, ordered, hourly timestamps on the native time grid. Keep missing meter values empty. The SHA-256 digests in the repository root refer to exact CSV bytes, including timestamp format, line endings and numeric precision. The campus label ASU is the identifier used by the experiment scripts.

For a cached BDG2 run, use `python public_fox.py --meter-cache /path/to/meters`. The directory must contain `electricity.csv`, `hotwater.csv` and `chilledwater.csv`. Each has the timestamp and the corresponding meter-name column for the same Fox building. The script rejects a different reconstructed digest. The public input spans 17,544 hours during 2016–2017. See the [BDG2 data license](https://github.com/buds-lab/building-data-genome-project-2/blob/9b97ccbe90096aff42ed4fd6493bf7ae692d7118/LICENSE).

The archived campus input has 8,760 hourly rows. Obtain it through an authorized source before attempting the full benchmark. A daily aggregate or a different year changes the inputs. Use `check_inputs.py` to inspect the boundaries for an exact match.

## Method map

| Module | Behavior |
|---|---|
| `benchmark.py` | Chronological split at floor(0.7 n) and floor(0.8 n). Build each 24-input, four-label window inside one partition. Forward-fill at most three input hours. Reject missing labels. Apply a common admissible-input mask before feature selection. |
| `screen.py` | Rank one-hour-ahead predictors on training observations with MIC, random-forest TreeSHAP and weekly rank stability. Min–max scale each component and combine with weights 0.4, 0.4 and 0.2. Retain the top three. |
| `source/models/CrossLinear_kan.py`, `source/kan/effKAN.py` | Normalize windows, mix channels, embed two padded length-16 patches, apply the spline transform to each patch, decode and restore target scale. The spline maps the embedding dimension to itself. The width parameter controls the feed-forward layers in the patch encoder and decoder. |
| `neural.py` | Fit channel scaling on training windows. Use Adam, batch size 256, a 50-epoch cap and patience 10. Select on validation error, then score four leads on held-out observations. |
| `search.py`, `optimizers.py`, `stages.py` | Validation-only ALA, SSA, RIME, WOA, PSO and CPO searches. Each candidate counts toward the budget, including initialization. Journals record the proposals and losses. |
| `collect.py`, `paired_tests.py` | Check origins, leads, targets and scores. Compute paired block intervals and lead-specific tests with Holm adjustment. MAPE excludes zero targets. |

M1 and M2 use CrossLinear with all or selected predictors. M3 and M5 use CrossKAN with all or selected predictors. M4 uses a parameter-matched SiLU MLP with selected predictors. M6 trains CrossKAN with validation-selected settings. The fixed four-channel M5 run uses three selected predictors plus target history, a learning rate of 0.0001, dimension 64 and width 100.

## Six-task benchmark

Use a Linux CUDA environment with a suitable PyTorch installation. The pinned CPU test packages and archived GPU versions are documented separately. Keep a single worker for this sequence. The study schedule includes many thousands of fits. Run the small CPU example before starting it. Supply both exact CSV files in a fresh checkout.

~~~sh
mkdir -p output
python check_inputs.py ASU BDG2
python benchmark.py
python uncertainty.py
python flat_history.py
python winter_validation.py --screen
python profile_models.py --source source
python sweep.py
python cli_queue.py --include-original
python collect.py
python completeness.py
python paired_tests.py
python final_tables.py
~~~

The queue option includes the seed-42 ALA search for campus electricity. That task compares six optimizers across ten search seeds. The other five tasks use one ALA-selected configuration per task across ten training seeds. The completeness check requires 300 fixed tests, 660 grid-selected tests, 110 population-selected tests, 60 seasonal sensitivity tests and 19,752 candidate fits. Final CSV tables are generated under `output/tables/`. Do not release the generated experiment tree with the software.

## Paired weather sensitivity

This optional workflow uses the same campus input and a matching 365-day local hourly weather series. The weather source is an hourly NASA POWER UTC point response for a candidate location. The repository does not distribute site coordinates or observations. Supply T2M, T2MDEW, RH2M and ALLSKY_SFC_SW_DWN for every UTC hour covering the local calendar year in America/Phoenix, including the necessary hours in the next UTC year. Set WEATHER_YEAR to that local year and POWER_JSON to the response path.

~~~sh
python check_inputs.py ASU
python prepare_weather.py "$POWER_JSON" --year "$WEATHER_YEAR"
python sensitivity.py
python train_pairs.py
~~~

Weather conversion refuses to overwrite an existing table. Screening verifies time alignment, uses history at or before the forecast origin and writes to `out/`. The 510 entries in `parameters.json` contain only the model identifier and training hyperparameters for the target, comparison and seed. Paired training requires CUDA, keeps the GPU model fixed across restarts and writes local results to `gpu/`. Only groups whose input lists change are refit. Treat both output directories as sensitive.
