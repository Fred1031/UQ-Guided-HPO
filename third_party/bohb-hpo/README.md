# Third-party code: bohb-hpo

- Upstream: <https://github.com/goktug97/bohb-hpo> (PyPI package `bohb-hpo`, version 0.5.2, commit `87ae709`)
- License: MIT, Copyright (c) 2020 Göktuğ Karakaşlı. The full license text is in [`LICENSE`](LICENSE) (copied verbatim from upstream).

The unmodified package is a dependency (`pip install bohb-hpo==0.5.2`); it provides the BOHB baseline used by
`examples/eval_model_quality_BOHB.py` and `examples/eval_model_quality_BOHB_fraction.py`.

The following files in this repository are copies or modified copies of upstream `bohb/configspace.py` and
`bohb/bohb.py` and remain under the upstream MIT license above:

| File(s) | Relation to upstream |
|---|---|
| `bohb/configspace.py`, `boss/configspace.py` | Copy of upstream `bohb/configspace.py`. |
| `bohb/bohb.py` | BOHB+: upstream `bohb/bohb.py` with the successive-halving step replaced by the UQ-guided selection (`utils_SD.py`) and budget accounting. |
| `bohb/bohb_learning.py` | Same as `bohb/bohb.py`, with the learning-curve-based estimate in `utils_Learning.py`. |
| `boss/boss.py` | Sub-sampling (SS) baseline built on the upstream `BOHB` class skeleton. |
| `boss/boss_plus.py`, `boss/boss_plus_learning.py` | SS+: the SS implementation above with the UQ-guided candidate comparison. |
