"""Controlled scenario designs with analytic population ES rankings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from review_common import (ALPHA, REVIEW, SEED, auc, gains, logit_predict,
                           random_generator)
from study import IDIO, MU, STRESS, VOL, build, expected_shortfall, scan

PERSISTENCES = (0., .80, .96)
COUNTS = (75, 747)
DESIGNS = ('daily', 'ten_disjoint', 'ten_overlap')


def stress_count_mass(h, rho):
    """Probability of each stress count in a stationary h-day window."""
    transition = np.array([[1 - (1 - rho) * STRESS, (1 - rho) * STRESS],
                           [(1 - rho) * (1 - STRESS), rho + (1 - rho) * STRESS]])
    joint = np.zeros((2, h + 1))
    joint[0, 0], joint[1, 1] = 1 - STRESS, STRESS
    for _ in range(1, h):
        joint = np.vstack((transition[:, 0] @ joint, np.r_[0., (transition[:, 1] @ joint)[:-1]]))
    return joint.sum(axis=0)


def population_es(h, rho):
    """Analytic ES of 100(1-exp(-X/100)) under a normal mixture for X."""
    mass = stress_count_mass(h, rho)
    stress = np.arange(h + 1)
    means = (h - stress[:, None]) * MU[0] + stress[:, None] * MU[1]
    sigma = np.sqrt((h - stress) * (VOL[0] ** 2 + IDIO ** 2) +
                    stress * (VOL[1] ** 2 + IDIO ** 2))
    values = []
    for mean in means.T:
        def survival(q):
            return mass @ norm.sf((q - mean) / sigma)
        q = brentq(lambda x: survival(x) - ALPHA, -100., 100.)
        expo = np.exp(-mean / 100 + sigma ** 2 / 20000)
        truncated = norm.sf((q - mean + sigma ** 2 / 100) / sigma)
        values.append(100 * (1 - (mass @ (expo * truncated)) / ALPHA))
    return np.array(values)


def verify_truth():
    from scipy.stats import binom

    for h in (1, 10):
        mass = stress_count_mass(h, 0.)
        np.testing.assert_allclose(mass, binom.pmf(np.arange(h + 1), h, STRESS), atol=1e-14)
        for rho in PERSISTENCES:
            mass = stress_count_mass(h, rho)
            np.testing.assert_allclose([mass.sum(), mass @ np.arange(h + 1)], [1., h * STRESS])
            rng = random_generator(93, h, int(100 * rho))
            counts = rng.choice(h + 1, size=1_000_000, p=mass / mass.sum())
            mean = (h - counts[:, None]) * MU[0] + counts[:, None] * MU[1]
            sigma = np.sqrt((h - counts) * (VOL[0] ** 2 + IDIO ** 2) +
                            counts * (VOL[1] ** 2 + IDIO ** 2))
            loss = mean + sigma[:, None] * rng.normal(size=mean.shape)
            mixture = expected_shortfall(-100 * np.expm1(-loss / 100), ALPHA)
            np.testing.assert_allclose(mixture, population_es(h, rho), atol=.065)


def daily_log_losses(rho, n, rng):
    renewal = rng.random(n) >= rho
    renewal[0] = True
    latest = np.maximum.accumulate(np.where(renewal, np.arange(n), 0))
    state = (rng.random(n) < STRESS)[latest].astype(int)
    daily = (MU[state] + VOL[state, None] * rng.standard_normal((n, 1)) +
             IDIO * rng.standard_normal((n, len(MU[0]))))
    return daily, state


def fresh_innovations(state, n, common, individual):
    """Use the same overlapping state paths, but draw fresh shocks per start."""
    counts = np.lib.stride_tricks.sliding_window_view(state[:n + 9], 10).sum(axis=1)
    mean = (10 - counts[:, None]) * MU[0] + counts[:, None] * MU[1]
    sigma = np.sqrt((10 - counts) * VOL[0] ** 2 + counts * VOL[1] ** 2)
    total = mean + sigma[:, None] * common + np.sqrt(10) * IDIO * individual
    return -100 * np.expm1(-total / 100)


def library(daily, n, design):
    if design == 'daily':
        total = daily[:n]
    elif design == 'ten_disjoint':
        total = daily[:n * 10].reshape(n, 10, daily.shape[1]).sum(axis=1)
    else:
        prefix = np.vstack((np.zeros((1, daily.shape[1])), np.cumsum(daily[:n + 9], axis=0)))
        total = prefix[10:] - prefix[:-10]
    return -100 * np.expm1(-total / 100)


def evaluate(losses):
    base = expected_shortfall(losses, ALPHA)
    winner, runner = np.argsort(base, kind='stable')[:2]
    # The affected unit here is a scenario start. Match the upper deletion
    # fraction to 30/747 rather than calling it the same calendar budget.
    max_deletion = round(30 * len(losses) / 747)
    exact, _ = scan(losses, 1, ALPHA, np.arange(1, max_deletion + 1))
    regret, first = gains(exact, len(losses), winner)
    return int(winner), (base[runner] - base[winner]) / base[winner], regret / base[winner], first


def batch(task):
    p, start, stop = task
    rho = PERSISTENCES[p]
    truths = {h: population_es(h, rho) for h in (1, 10)}
    rows = []
    for r in range(start, stop):
        rng = random_generator(11, p, r)
        daily, state = daily_log_losses(rho, max(COUNTS) * 10, rng)
        for n in COUNTS:
            for design in DESIGNS:
                actual = library(daily, n, design)
                span = {'daily': n, 'ten_disjoint': 10 * n, 'ten_overlap': n + 9}[design]
                ref = library(daily[rng.permutation(span)], n, design)
                index, gap, regret, first = evaluate(actual)
                _, null_gap, null_regret, _ = evaluate(ref)
                truth = truths[1 if design == 'daily' else 10]
                rows.append(dict(rho=rho, rep=r, n=n, design=design, winner=index,
                                 wrong=index != truth.argmin(), true_regret_bp=100 * (truth[index] - truth.min()),
                                 gap=gap, regret=regret, first=first, shuffled_gap=null_gap,
                                 shuffled_regret=null_regret, eligible=gap >= .01, material=regret >= .01))
            fresh = random_generator(12, p, r, n)
            common = fresh.normal(size=(n, 1))
            idiosyncratic = fresh.normal(size=(n, len(MU[0])))
            index, gap, regret, first = evaluate(fresh_innovations(state, n, common, idiosyncratic))
            shuffled_state = state[fresh.permutation(n + 9)]
            _, null_gap, null_regret, _ = evaluate(fresh_innovations(shuffled_state, n, common, idiosyncratic))
            truth = truths[10]
            rows.append(dict(rho=rho, rep=r, n=n, design='ten_fresh_shocks', winner=index,
                             wrong=index != truth.argmin(), true_regret_bp=100 * (truth[index] - truth.min()),
                             gap=gap, regret=regret, first=first, shuffled_gap=null_gap,
                             shuffled_regret=null_regret, eligible=gap >= .01, material=regret >= .01))
    return rows


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    radius = norm.ppf(.975) * x.std(ddof=1) / np.sqrt(len(x))
    return mean, mean - radius, mean + radius


def summarize(table):
    outcomes, effects, performance = [], [], []
    for keys, sample in table.groupby(['rho', 'n', 'design']):
        rho, n, design = keys
        eligible = sample[sample.eligible]
        mean, lo, hi = mean_ci(sample.regret - sample.shuffled_regret)
        outcomes.append(dict(rho=rho, n=n, design=design, histories=len(sample), eligible=len(eligible),
                             material_rate=sample.material.mean(),
                             conditional_material_rate=eligible.material.mean(), mean_regret=sample.regret.mean(),
                             population_wrong_rate=sample.wrong.mean(), mean_true_regret_bp=sample.true_regret_bp.mean(),
                             shuffle_difference=mean, shuffle_lower=lo, shuffle_upper=hi))
        train = sample.rep.to_numpy() % 2 == 0
        y = sample.wrong.to_numpy(dtype=int)
        x = np.log1p(100 * sample.gap.to_numpy()[:, None])
        z = np.column_stack((x, np.log1p(100 * sample.regret), sample['first']))
        p0 = logit_predict(x[train], y[train], x[~train])
        p1 = logit_predict(z[train], y[train], z[~train])
        y = y[~train]
        brier0, brier1 = (p0 - y) ** 2, (p1 - y) ** 2
        difference, lo, hi = mean_ci(brier1 - brier0)
        performance.append(dict(rho=rho, n=n, design=design, test=len(y), errors=y.sum(),
                                gap_auc=auc(y, p0), audit_auc=auc(y, p1), gap_brier=brier0.mean(),
                                audit_brier=brier1.mean(), difference=difference, lower=lo, upper=hi))
    for (rho, n), sample in table.groupby(['rho', 'n']):
        for variable in ('regret', 'material', 'wrong'):
            values = sample.pivot(index='rep', columns='design', values=variable).astype(float)
            for effect, a, b in [('aggregation', 'ten_disjoint', 'daily'),
                                 ('overlap', 'ten_overlap', 'ten_disjoint'),
                                 ('shock_reuse', 'ten_overlap', 'ten_fresh_shocks'),
                                 ('state_sequence_overlap', 'ten_fresh_shocks', 'ten_disjoint')]:
                estimate, lo, hi = mean_ci(values[a] - values[b])
                effects.append(dict(rho=rho, n=n, variable=variable, effect=effect,
                                    point=estimate, lower=lo, upper=hi))
    for (rho, design), sample in table.groupby(['rho', 'design']):
        for variable in ('regret', 'material', 'wrong'):
            variants = sample.pivot(index='rep', columns='n', values=variable).astype(float)
            estimate, lo, hi = mean_ci(variants[max(COUNTS)] - variants[min(COUNTS)])
            effects.append(dict(rho=rho, n=max(COUNTS), variable=variable, effect=f'count_{design}',
                                point=estimate, lower=lo, upper=hi))
    return map(pd.DataFrame, (outcomes, effects, performance))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--replications', type=int, default=4000)
    args = parser.parse_args()
    start = time.perf_counter()
    REVIEW.mkdir(exist_ok=True)
    build()
    verify_truth()
    tasks = [(p, i, min(i + 100, args.replications)) for p in range(len(PERSISTENCES))
             for i in range(0, args.replications, 100)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(batch, tasks), 1):
            rows.extend(result)
            if i % 20 == 0 or i == len(tasks):
                print(f'Simulation review batches {i}/{len(tasks)}', flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(REVIEW / 'experiment_simulation.csv.gz', index=False)
    for name, result in zip(('simulation_cells', 'simulation_contrasts', 'simulation_predictions'), summarize(raw)):
        result.to_csv(REVIEW / f'{name}.csv', index=False)
    truth = [{'rho': rho, 'horizon': h, 'candidate': j + 1, 'population_es_percent': risk}
             for rho in PERSISTENCES for h in (1, 10) for j, risk in enumerate(population_es(h, rho))]
    pd.DataFrame(truth).to_csv(REVIEW / 'population_truth.csv', index=False)
    (REVIEW / 'simulation_run.json').write_text(json.dumps(
        dict(workers=args.workers, seed=SEED, replications=args.replications, cells=len(raw),
             seconds=time.perf_counter() - start), indent=2) + '\n')


if __name__ == '__main__':
    main()
