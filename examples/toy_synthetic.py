"""
A small synthetic example of the UQ-guided HPO methods.

It builds a table of synthetic, noisy learning curves (one curve per candidate
hyperparameter configuration, accuracy in [0, 1] per epoch). Some candidates
learn fast but plateau low, others learn slowly but end higher, so early
rankings can be misleading.

The table is queried through the same interface the experiment scripts use for
NAS-Bench-201 (see e.g. examples/eval_SH_plus_fraction_learning.py):

    objective(resources, integer=0, checkpoint=None) -> (accuracy, integer)

where `integer` is the candidate id and `resources` is the epoch index. The
following methods are run:

    SH    baseline_SH.successive_halving
    SH+   successive_discarding.successive_discarding
    SH+lc learning_curve.successive_discarding          (learning-curve variant)
    HB    baseline_HB.hyperband
    HB+   hpo.hyperband_plus

As in the experiment scripts, SH / SH+ report `hyperparameters[0]['integer']`
as their pick, and HB / HB+ report the highest-scoring returned candidate.
Candidates are drawn with the same rule as in the NAS-Bench-201 experiments
(ids 4, 5, 6 and >= 10), so picks are scored against the eligible ids
{4, 5, 6, 10, ..., N-1}.

Usage:
    python examples/toy_synthetic.py                 # 1 trial, all five methods
    python examples/toy_synthetic.py --trials 5      # average over 5 synthetic tables
    python examples/toy_synthetic.py --no-hb         # skip HB / HB+
"""

import argparse
import contextlib
import io
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")  # silence deprecation noise from old dependency versions

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from skopt.space import Integer


def quiet_import():
    """Import the HPO modules."""
    import baseline_SH
    import baseline_HB
    import successive_discarding as sd_module
    import learning_curve
    import hpo
    return baseline_SH, baseline_HB, sd_module, learning_curve, hpo


def make_curves(n_candidates, n_epochs, rng, noise=0.008):
    """Synthetic noisy learning curves, shape (n_candidates, n_epochs), values in [0, 1].

    acc(t) = final - gap * (t + 1) ** (-speed) + noise
    Fast learners (large `speed`) get a slightly lower `final` on average, so the
    ranking after a few epochs is often not the ranking at convergence.
    """
    t = np.arange(n_epochs, dtype=float)
    speed = rng.uniform(0.3, 1.5, size=n_candidates)
    final = rng.uniform(0.80, 0.93, size=n_candidates) - 0.04 * (speed - 0.9)
    gap = rng.uniform(0.3, 0.6, size=n_candidates)
    curves = final[:, None] - gap[:, None] * (t[None, :] + 1.0) ** (-speed[:, None])
    curves = curves + rng.normal(0.0, noise, size=curves.shape)
    return np.clip(curves, 0.01, 0.99), final


def eligible_ids(n_candidates):
    return [i for i in range(n_candidates) if i >= 10 or i in (4, 5, 6)]


def run_quiet(fn, **kwargs):
    buf_out, buf_err = io.StringIO(), io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        result = fn(**kwargs)
    return result, time.time() - start


def main():
    parser = argparse.ArgumentParser(description="Synthetic example of SH, SH+, HB and HB+.")
    parser.add_argument("--trials", type=int, default=1, help="number of independent synthetic tables")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidates", type=int, default=20, help="candidate ids 0..N-1 (N <= 47 keeps SH and SH+ on the same id set)")
    parser.add_argument("--epochs", type=int, default=100, help="length of each synthetic curve")
    parser.add_argument("--no-hb", action="store_true", help="skip HB / HB+ (slower)")
    args = parser.parse_args()

    baseline_SH, baseline_HB, sd_module, learning_curve, hpo = quiet_import()

    N, T = args.candidates, args.epochs
    ids = eligible_ids(N)
    # Budgets are much smaller than in the experiment scripts (250 per round / 1250 total for 50 candidates) so
    # that the example finishes in seconds: the UQ step evaluates many scipy normal pdf/cdf calls.
    round_budget = 3 * N      # per-round budget for SH+ (in epochs)
    budget = 5 * round_budget # total budget (in epochs)
    print("Synthetic example")
    print("candidates: ids 0..%d, eligible ids: %d, epochs per curve: %d, budget: %d epochs" % (N - 1, len(ids), T, budget))

    summary = {}
    for trial in range(args.trials):
        rng = np.random.RandomState(args.seed + trial)
        curves, _ = make_curves(N, T, rng)
        truth = curves[:, -1]  # "converged" accuracy = accuracy at the last epoch
        best_id = max(ids, key=lambda i: truth[i])
        ranking = sorted(ids, key=lambda i: -truth[i])

        def objective(resources, integer=0, checkpoint=None):
            e = int(min(max(resources, 0), T - 1))
            return float(curves[integer, e]), integer

        dims = [Integer(0, N - 1, name="integer")]
        methods = [
            ("SH", lambda: baseline_SH.successive_halving(
                objective=objective, dimensions=dims, max_resources_per_model=80, downsample=2,
                initial_resources=5, n_models=N, random_seed=None, progress_bar=False), "first"),
            ("SH+", lambda: sd_module.successive_discarding(
                objective=objective, dimensions=dims, max_resources_per_round=round_budget,
                total_budgets=budget, threshold=0.9, initial_resources=3, n_models=N,
                random_seed=None, progress_bar=False, test=True), "first"),
            ("SH+lc", lambda: learning_curve.successive_discarding(
                objective=objective, dimensions=dims, max_resources_per_round=round_budget,
                total_budgets=budget, threshold=0.9, initial_resources=3, n_models=N,
                random_seed=None, progress_bar=False, test=True), "first"),
        ]
        if not args.no_hb:
            methods += [
                ("HB", lambda: baseline_HB.hyperband(
                    objective=objective, dimensions=dims, max_resources_per_model=27,
                    total_resources=budget, random_seed=args.seed + trial, progress_bar=False), "best"),
                ("HB+", lambda: hpo.hyperband_plus(
                    objective=objective, dimensions=dims, max_resources_per_model=27,
                    total_resources=budget, random_seed=args.seed + trial, progress_bar=False), "best"),
            ]

        print("\n--- trial %d: best eligible id = %d (final acc %.4f)" % (trial, best_id, truth[best_id]))
        for name, call, pick_rule in methods:
            (scores, hparams), secs = run_quiet(lambda **_: call())
            if len(hparams) == 0:
                print("  %-6s returned no candidate" % name)
                continue
            if pick_rule == "first":
                pick = hparams[0]["integer"]
            else:
                pick = sorted(zip(scores, hparams), key=lambda k: -k[0])[0][1]["integer"]
            pick = int(pick)
            regret = 100.0 * (truth[best_id] - truth[pick])
            rank = ranking.index(pick) + 1 if pick in ranking else None
            summary.setdefault(name, []).append((regret, rank))
            print("  %-6s picked id %3d | top-1 rank %s | regret %.2f%% | %.1fs" % (
                name, pick, rank if rank is not None else "n/a", regret, secs))

    print("\n=== mean over %d trial(s)" % args.trials)
    for name, vals in summary.items():
        regrets = [v[0] for v in vals]
        ranks = [v[1] for v in vals if v[1] is not None]
        print("  %-6s mean regret %.2f%% | mean top-1 rank %.2f" % (name, float(np.mean(regrets)), float(np.mean(ranks)) if ranks else float("nan")))


if __name__ == "__main__":
    main()
