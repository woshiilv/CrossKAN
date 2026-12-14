# Third-party components

| Component | Use in this package | Upstream attribution |
|---|---|---|
| CrossLinear | Encoder, decoder and study adaptations | [LINKE Lab, official implementation](https://github.com/mumiao2000/CrossLinear/tree/d22366e2f59ced560a02b2b1c7cc673e3c02a13f). Local CrossLinear and upstream forecasting definitions match after Python syntax parsing. See notices/CrossLinear-MIT.txt. |
| Efficient KAN | Local spline-layer variant | [Huanqi Cao, efficient-kan](https://github.com/Blealtan/efficient-kan/tree/7b6ce1c87f18c8bc90c208f6b494042344216b11). The archived study implementation has local differences. See notices/efficient-kan-MIT.txt. |
| Time-Series-Library and the CrossLinear distribution | Transformer-family comparators, embeddings, normalization and masking | [THUML, Time-Series-Library](https://github.com/thuml/Time-Series-Library). These source snapshots and study adaptations differ from current upstream versions. Both notices/TSLib-MIT.txt and notices/CrossLinear-MIT.txt are retained. |
| ALA | Budgeted Python implementation, initialized and driven with NumPy | [Xiao and colleagues, algorithm paper](https://doi.org/10.1007/s10462-024-11023-7), [authors' reference](https://github.com/StevenShaw98/Artificial-Lemming-Algorithm/tree/c1f9e0d8d61b84ed51427faa9c897e7928f34824). The original MATLAB archive is not included. |
| MEALPY and porcupy | Five comparison optimizers installed separately | MEALPY 3.0.3 and porcupy 0.2.0. The package does not distribute their wheels. |
| minepy/libmine | MIC screening | The screening program fetches two upstream source files from [minepy 1.2.6](https://github.com/minepy/minepy/tree/1.2.6), verifies both SHA-256 hashes, and compiles locally. libmine is not redistributed in this archive. |
| BDG2 | Data downloaded by the user when requested | [Pinned project release sources and license](https://github.com/buds-lab/building-data-genome-project-2/tree/9b97ccbe90096aff42ed4fd6493bf7ae692d7118). Data are not included. |
