# UQ-Guided Hyperparameter Optimization for Iterative Learners

**Jiesong Liu, Feng Zhang, Jiawei Guan, Xipeng Shen.**
*UQ-Guided Hyperparameter Optimization for Iterative Learners.* Advances in Neural Information Processing Systems 37 (NeurIPS 2024), pp. 386–415.
[[Paper]](https://proceedings.neurips.cc/paper_files/paper/2024/hash/010c5ba0cafc743fece8be02e7adb8dd-Abstract-Conference.html) [[PDF]](https://proceedings.neurips.cc/paper_files/paper/2024/file/010c5ba0cafc743fece8be02e7adb8dd-Paper-Conference.pdf)

Early-stopping and multi-fidelity HPO methods rank candidates on partially trained models and often discard the
eventual best one. The UQ-guided scheme models the converged performance of each candidate as a Gaussian, computes the
confidence that the best candidate is among the current top *k*, and keeps the smallest *k* whose confidence exceeds a
threshold. This repository contains the UQ-guided versions of Successive Halving (SH+), Hyperband (HB+), BOHB (BOHB+)
and Sub-sampling (SS+), their baselines, and the scripts for the NAS-Bench-201 and ridge-regression experiments.

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.7 and 3.13 on CPU. The ridge-regression notebook additionally needs Jupyter.

## Data

**NAS-Bench-201** (Figure 3, Figures 6–9, Table 1). The scripts read NAS-Bench-201 through the NATS-Bench API
(`nats_bench`, installed above). Download `NATS-tss-v1_0-3ffb9-simple` from
[NATS-Bench](https://github.com/D-X-Y/NATS-Bench) and extract it into `$TORCH_HOME` (default `~/.torch`), so that
`$TORCH_HOME/NATS-tss-v1_0-3ffb9-simple/` exists.

**YearPredictionMSD** (Figure 12). Download the dataset from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd) and save it as
`data/year_prediction.csv` with a header line. Then run `data/msd_ridge_sgd_curves.ipynb` from the `data/` directory;
it trains ridge regression with SGD for a grid of L2 penalties and writes the learning curves to `data/sgd_results.csv`.

## Quick start

A small synthetic example runs SH, SH+, HB and HB+ on noisy synthetic learning curves in about ten seconds on a CPU
and needs no data:

```bash
python examples/toy_synthetic.py              # one synthetic problem
python examples/toy_synthetic.py --trials 5   # average over five problems
```

It prints, for each method, the selected candidate, its top-1 rank and its regret.

## Reproducing the results

Run each script from its own directory. Each run writes `log.txt` to `../EXP/<model_name>-<timestamp>/` or
`../EXP-Learning/<model_name>-<timestamp>/` (change the location with `--checkpoint_path`). `tools/parser.py`, run in
that folder, converts the candidates logged by a sweep over the 33 budget fractions into top-1 ranks.

Scripts that define `dataset = ...` near the top select the NAS-Bench-201 dataset there: `'ImageNet16-120'`
(Figure 3), `'cifar10-valid'` (Figures 6–7) or `'cifar100'` (Figures 8–9).

| Paper result | Method | Command |
|---|---|---|
| Figure 3, Figures 6–9 | SH, SH+ | `cd examples && python eval_model_SD_SH_nasbench2.py` |
| | SH+ (learning-curve estimate) | `cd examples && python eval_SH_plus_fraction_learning.py` |
| | HB | `cd examples && python eval_model_quality_HB.py` |
| | HB+ | `cd examples && python eval_HB_plus_fraction.py` (learning-curve estimate: `eval_HB_plus_fraction_learning.py`) |
| | BOHB | `cd examples && python eval_model_quality_BOHB_fraction.py` |
| | BOHB+ | `cd bohb && python bohb_eval_fraction.py` (learning-curve estimate: `bohb_eval_fraction_learning.py`) |
| | SS | `cd boss && python ss_eval_fraction.py` |
| | SS+ | `cd boss && python ss_plus_eval_fraction.py` (learning-curve estimate: `ss_plus_eval_fraction_learning.py`) |
| Table 1 (NAS-Bench-201) | SH+ | `cd examples && python eval_budget_SH.py` |
| | HB+ | `cd examples && python eval_budget_HB.py` |
| | BOHB+ | `cd bohb && python eval_budget_BOHB.py` |
| Figure 12 | SH, SH+ on ridge regression | run `data/msd_ridge_sgd_curves.ipynb`, then `cd examples && python eval_msd_ridge.py` |

The budget-fraction scripts sweep the fractions listed in `ratio_list_SD`; the `eval_budget_*` scripts search for
the smallest fraction of the budget at which the UQ-guided method matches its baseline.

## Repository structure

```
.
├── successive_discarding.py   # SH+ (UQ-guided Successive Halving)
├── learning_curve.py          # SH+ with a learning-curve estimate of the converged accuracy
├── hpo.py                     # HB+ (hyperband_plus) and SH+
├── HB_plus_learning.py        # HB+ with the learning-curve estimate
├── baseline_SH.py             # Successive Halving
├── baseline_HB.py             # Hyperband
├── hpo_msd_ridge.py           # SH+ for the ridge-regression experiment
├── bohb/                      # BOHB+ and its experiment scripts
├── boss/                      # SS, SS+ and their experiment scripts
├── examples/                  # experiment scripts for SH, SH+, HB, HB+, BOHB; toy_synthetic.py
├── data/
│   ├── nasbench2/nats.py      # NAS-Bench-201 interface
│   ├── regression.py          # ridge-regression interface
│   ├── regression_result.py   # reads data/sgd_results.csv
│   └── msd_ridge_sgd_curves.ipynb
├── tools/parser.py            # log parser
└── third_party/bohb-hpo/      # license of the code derived from bohb-hpo
```

## Citation

```bibtex
@inproceedings{NEURIPS2024_010c5ba0,
 author = {Liu, Jiesong and Zhang, Feng and Guan, Jiawei and Shen, Xipeng},
 booktitle = {Advances in Neural Information Processing Systems},
 doi = {10.52202/079017-0013},
 editor = {A. Globerson and L. Mackey and D. Belgrave and A. Fan and U. Paquet and J. Tomczak and C. Zhang},
 pages = {386--415},
 publisher = {Curran Associates, Inc.},
 title = {UQ-Guided Hyperparameter Optimization for Iterative Learners},
 url = {https://proceedings.neurips.cc/paper_files/paper/2024/file/010c5ba0cafc743fece8be02e7adb8dd-Paper-Conference.pdf},
 volume = {37},
 year = {2024}
}
```

## License

This repository is licensed under the MIT License (see [`LICENSE`](LICENSE)). The files derived from bohb-hpo, listed
in [`third_party/bohb-hpo/`](third_party/bohb-hpo/), keep their original MIT notice.

## Acknowledgements

The BOHB-based code builds on [bohb-hpo](https://github.com/goktug97/bohb-hpo) (MIT), and the Successive Halving and
Hyperband implementations start from a
[Hyperband implementation for scikit-optimize](https://gist.github.com/Deepblue129/2c5fae9daf0529ed589018c6353c9f7b).
The experiments use [NAS-Bench-201](https://github.com/D-X-Y/NAS-Bench-201) through the
[NATS-Bench](https://github.com/D-X-Y/NATS-Bench) API and the YearPredictionMSD dataset from the UCI Machine Learning
Repository. The data-loading cells of the ridge-regression notebook follow a public notebook by David Lowe.
