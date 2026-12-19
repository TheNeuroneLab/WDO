"""Paired horizon inference, chronology, and diagnostic validation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time

import numpy as np
import pandas as pd

from diagnostics import CRISES
from review_common import (ALPHA, BUDGET, MATERIAL, PANELS_ALL, REVIEW, SEED,
                           WINDOW, auc, circular_blocks, gains, logit_predict,
                           random_generator, rate_interval)
from study import (TOL, anchors, build, expected_shortfall, portfolio_returns,
                   read_panel, scan, scenario_losses)

LENGTHS = np.arange(1, BUDGET + 1)
N_SHUFFLE = 99
N_BOOTSTRAP = 199
N_RANDOM = 100
BLOCKS = (24, 36, 48, 60)
N_INFERENCE = 9999


def ewma_filter(returns, decay=.94, presample=60):
    variance = np.empty((len(returns) + 1, returns.shape[1]))
    variance[:presample] = np.nan
    variance[presample] = (returns[:presample] ** 2).mean(axis=0)
    for t in range(presample, len(returns)):
        variance[t + 1] = decay * variance[t] + (1 - decay) * returns[t] ** 2
    return np.sqrt(np.maximum(variance, 1e-12))


def candidate_comparisons(exact, baseline, pair):
    first, second = pair
    winner = np.where(baseline[first] <= baseline[second], first, second)
    runner = np.where(winner == first, second, first)
    gap = (baseline[runner] - baseline[winner]) / baseline[winner]
    regret = np.zeros(len(first))
    for length, values in enumerate(exact, 1):
        possible = values[:WINDOW - length + 1]
        regret = np.maximum(regret, (possible[:, winner] - possible[:, runner]).max(axis=0))
    return winner, gap, regret / baseline[winner]


def exact_quarter_reference(returns, original_losses, h, rng):
    n = len(returns)
    length = BUDGET

    def summarize(loss):
        base = expected_shortfall(loss, ALPHA)
        winner, runner = np.argsort(base, kind='stable')[:2]
        exact, _ = scan(loss, h, ALPHA, [length])
        scores = exact[0, :n - length + 1]
        regret = (scores[:, winner] - scores.min(axis=1)).max()
        return 100 * max(0., regret), (base[runner] - base[winner]) / base[winner]

    observed, gap = summarize(original_losses)
    daily = np.empty((N_SHUFFLE, 2))
    formed = np.empty_like(daily) if h > 1 else None
    for i in range(N_SHUFFLE):
        daily[i] = summarize(scenario_losses(returns[rng.permutation(n)], h))
        if formed is not None:
            formed[i] = summarize(original_losses[rng.permutation(len(original_losses))])
    out = {'observed_bp': observed, 'observed_gap_relative': gap}
    for name, null in [('day', daily), ('formed', formed)]:
        if null is not None:
            out[name + '_null_mean_bp'] = null[:, 0].mean()
            out[name + '_null_gap_relative'] = null[:, 1].mean()
            out[name + '_p'] = (1 + (null[:, 0] >= observed - 100 * TOL).sum()) / (N_SHUFFLE + 1)
    return out


def bootstrap_regret(losses, winner, rng):
    indices = circular_blocks(len(losses), 30, N_BOOTSTRAP, rng)
    mass = ALPHA * len(losses)
    count = int(mass)
    k = len(losses) - count - 1
    selected = np.partition(losses[indices], k, axis=1)
    scores = (selected[:, k + 1:].sum(axis=1) + (mass - count) * selected[:, k]) / mass
    regret = scores[:, winner] - scores.min(axis=1)
    return float((regret >= MATERIAL - TOL).mean()), float(np.mean(regret))


def calendar_benchmarks(exact, frozen, losses, baseline, dates, winner, rng):
    benchmark = {k: 0. for k in ('exact', 'influence', 'frozen', 'stress', 'random')}
    n = len(dates)
    episode_total = sum(n - length + 1 for length in LENGTHS)
    random_ids = np.sort(rng.choice(episode_total, N_RANDOM, replace=False))
    stress = np.column_stack([(dates >= first) & (dates <= last) for first, last in CRISES])
    prefix = np.vstack([np.zeros((1, len(CRISES)), dtype=int), np.cumsum(stress, axis=0)])
    offset = 0

    def gain(scores):
        return scores[:, winner] - scores.min(axis=1)

    for length, (values, fixed) in enumerate(zip(exact, frozen), 1):
        starts = np.arange(n - length + 1)
        h = n - len(losses) + 1
        affected = np.minimum(len(losses), starts + length) - np.maximum(0, starts - h + 1)
        fixed = fixed[:len(starts)]
        score = gain(values[:len(starts)])
        linear = baseline + (fixed - baseline) * (1 - affected[:, None] / len(losses))
        benchmark['influence'] = max(benchmark['influence'], float(gain(linear).max()))
        benchmark['frozen'] = max(benchmark['frozen'], float(gain(fixed).max()))
        benchmark['exact'] = max(benchmark['exact'], float(score.max()))
        available = np.any(prefix[starts + length] - prefix[starts] == length, axis=1)
        selected = random_ids[(random_ids >= offset) & (random_ids < offset + len(starts))] - offset
        if available.any():
            benchmark['stress'] = max(benchmark['stress'], float(score[available].max()))
        if len(selected):
            benchmark['random'] = max(benchmark['random'], float(score[selected].max()))
        offset += len(starts)
    probability, mean = bootstrap_regret(losses, winner, rng)
    return {**{k + '_bp': 100 * v for k, v in benchmark.items()},
            'bootstrap_probability': probability, 'bootstrap_regret_bp': 100 * mean,
            'stress_available': bool(stress.any())}


def future_outcome(frame, paths, h, year, winner, runner):
    selected = frame.loc[str(year + 1)]
    start = frame.index.get_loc(selected.index[0])
    stop = frame.index.get_loc(selected.index[-1]) + 2 - h
    scores = expected_shortfall(paths[start:stop], ALPHA)
    return 100 * (scores[winner] - scores[runner])


def batch(task):
    p, ends = task
    panel = PANELS_ALL[p]
    frame = read_panel(panel)
    daily = portfolio_returns(frame, .20)
    horizon_paths = {h: scenario_losses(daily, h) for h in (1, 10)}
    vol = ewma_filter(daily)
    quarter = set(anchors(frame.index, WINDOW, 'Q'))
    pair = np.triu_indices(daily.shape[1], 1)
    comparisons, alternatives, chronologies, benchmarks, outcomes = [], [], [], [], []
    for end in ends:
        begin = end + 1 - WINDOW
        dates = frame.index[begin:end + 1]
        info = {'panel': panel, 'date': str(dates[-1].date())}
        comparison = info.copy()
        pairs = {}
        for h, paths in horizon_paths.items():
            current = paths[begin:end + 2 - h]
            baseline = expected_shortfall(current, ALPHA)
            winner, runner = np.argsort(baseline, kind='stable')[:2]
            exact, frozen = scan(current, h, ALPHA, LENGTHS, with_frozen=end in quarter)
            pairs[h] = candidate_comparisons(exact, baseline, pair)
            regret, _ = gains(exact, WINDOW, winner)
            comparison.update({f'gap{h}_bp': 100 * (baseline[runner] - baseline[winner]),
                               f'regret{h}_bp': 100 * regret,
                               f'relative{h}': regret / baseline[winner]})
            if begin >= 60:
                filtered = daily[begin:end + 1] / vol[begin:end + 1] * vol[end + 1]
                filter_losses = scenario_losses(filtered, h)
                filter_base = expected_shortfall(filter_losses, ALPHA)
                i, j = np.argsort(filter_base, kind='stable')[:2]
                filter_scores, _ = scan(filter_losses, h, ALPHA, LENGTHS)
                filter_regret, _ = gains(filter_scores, WINDOW, i)
                alternatives.append(dict(info, horizon=h, gap_bp=100 * (baseline[runner] - baseline[winner]),
                                         regret_bp=100 * regret, filtered_gap_bp=100 * (filter_base[j] - filter_base[i]),
                                         filtered_regret_bp=100 * filter_regret,
                                         filtered_regret_relative=filter_regret / filter_base[i]))
            if end in quarter:
                chronologies.append(dict(info, horizon=h, **exact_quarter_reference(
                    daily[begin:end + 1], current, h, random_generator(1, p, int(end), h))))
                benchmarks.append(dict(info, horizon=h, **calendar_benchmarks(
                    exact, frozen, current, baseline, dates, winner, random_generator(2, p, int(end), h))))
            if dates[-1].month == 12 and dates[-1].year < frame.index[-1].year:
                pair_regret, first = gains(exact, WINDOW, winner, runner)
                future = future_outcome(frame, paths, h, dates[-1].year, winner, runner)
                outcomes.append(dict(info, horizon=h, year=dates[-1].year, winner=frame.columns[winner],
                                     runner=frame.columns[runner], gap_relative=(baseline[runner] - baseline[winner]) / baseline[winner],
                                     pair_regret_relative=pair_regret / baseline[winner], first=first, future_bp=future,
                                     reversal=future > 100 * TOL))
        w1, gap1, r1 = pairs[1]
        w10, gap10, r10 = pairs[10]
        eligible = (np.minimum(gap1, gap10) >= .01) & (np.maximum(gap1, gap10) <= 2 * np.minimum(gap1, gap10))
        for name, mask in [('pair', eligible), ('same', eligible & (w1 == w10))]:
            comparison.update({f'{name}_n': mask.sum(), f'{name}_r1': (mask & (r1 >= .01)).sum(),
                               f'{name}_r10': (mask & (r10 >= .01)).sum(),
                               f'{name}_gain1': r1[mask].sum(), f'{name}_gain10': r10[mask].sum()})
        comparisons.append(comparison)
    return comparisons, alternatives, chronologies, benchmarks, outcomes


def inference(paired):
    output = []
    for p, panel in enumerate(PANELS_ALL):
        sample = paired[paired.panel == panel].sort_values('date')
        ones = np.ones(len(sample), dtype=int)
        g1, g10 = sample.regret1_bp.to_numpy(), sample.regret10_bp.to_numpy()
        m1, m10 = g1 >= 5 - 100 * TOL, g10 >= 5 - 100 * TOL
        a1, a10 = sample.gap1_bp.to_numpy() >= 5, sample.gap10_bp.to_numpy() >= 5
        common = a1 & a10
        definitions = [('unconditional_5bp', m1, m10, ones, ones),
                       ('original_eligible_5bp', m1 & a1, m10 & a10, a1, a10),
                       ('common_eligible_5bp', m1 & common, m10 & common, common, common),
                       ('unconditional_regret_bp', g1, g10, ones, ones),
                       ('common_regret_bp', g1 * common, g10 * common, common, common)]
        for pair in ('pair', 'same'):
            n = sample[f'{pair}_n'].to_numpy()
            definitions.append((f'{pair}_normalized_1pct', sample[f'{pair}_r1'].to_numpy(),
                                sample[f'{pair}_r10'].to_numpy(), n, n))
            definitions.append((f'{pair}_normalized_regret', sample[f'{pair}_gain1'].to_numpy(),
                                sample[f'{pair}_gain10'].to_numpy(), n, n))
        for block in BLOCKS:
            picks = circular_blocks(len(sample), block, N_INFERENCE, random_generator(3, p, block))
            for name, y1, y10, n1, n10 in definitions:
                output.extend(dict(panel=panel, estimand=name, block=block, contrast=label,
                                   point=float(y.sum() / n.sum()), lower=interval[0], upper=interval[1],
                                   origins=len(sample), observations=int(n.sum()))
                              for label, y, n, interval in [
                                  ('1', y1, n1, rate_interval(y1, n1, picks)),
                                  ('10', y10, n10, rate_interval(y10, n10, picks))])
                if name != 'original_eligible_5bp':
                    delta = y10.astype(float) - y1
                    interval = rate_interval(delta, n1, picks)
                    output.append(dict(panel=panel, estimand=name, block=block, contrast='10-1',
                                       point=delta.sum() / n1.sum(), lower=interval[0], upper=interval[1],
                                       origins=len(sample), observations=int(n1.sum())))
    return pd.DataFrame(output)


def score_benchmarks(frame):
    rows = []
    for (panel, h), sample in frame.groupby(['panel', 'horizon']):
        target = sample.exact_bp.to_numpy() >= 5 - 100 * TOL
        for method in ('random_bp', 'stress_bp', 'influence_bp', 'frozen_bp',
                       'bootstrap_probability', 'bootstrap_regret_bp'):
            threshold = .10 if method.endswith('probability') else 5
            values = sample[method].to_numpy()
            signal = values >= threshold - 100 * TOL
            rows.append(dict(panel=panel, horizon=h, method=method, n=len(target), positives=target.sum(),
                             signals=signal.sum(), true_positives=(signal & target).sum(),
                             false_positives=(signal & ~target).sum(), auc=auc(target, values)))
    return pd.DataFrame(rows)


def forward_predictions(frame):
    predictions = []
    for h, hsample in frame.groupby('horizon'):
        hsample = hsample.sort_values(['year', 'panel']).reset_index(drop=True)
        panel_indicators = pd.get_dummies(hsample.panel).to_numpy(dtype=float)
        gap = np.log1p(100 * hsample.gap_relative.to_numpy())
        base = np.column_stack((gap, panel_indicators[:, 1:]))
        augmented = np.column_stack((base, np.log1p(100 * hsample.pair_regret_relative), hsample['first']))
        y = hsample.reversal.to_numpy(dtype=int)
        for year in sorted(hsample.year.unique()):
            train = (hsample.year < year).to_numpy()
            test = (hsample.year == year).to_numpy()
            if hsample.loc[train, 'year'].nunique() < 15 or len(np.unique(y[train])) < 2:
                continue
            outcome = hsample.loc[test].copy()
            outcome['gap_only'] = logit_predict(base[train], y[train], base[test])
            outcome['gap_audit'] = logit_predict(augmented[train], y[train], augmented[test])
            predictions.append(outcome)
    return pd.concat(predictions, ignore_index=True)


def forward_scores(predictions):
    rows = []
    for h, sample in predictions.groupby('horizon'):
        y = sample.reversal.to_numpy(dtype=float)
        a, b = [sample[key].to_numpy() for key in ('gap_only', 'gap_audit')]
        tests = [('brier', (y - a) ** 2, (y - b) ** 2),
                 ('log_loss', -y * np.log(a) - (1 - y) * np.log(1 - a),
                  -y * np.log(b) - (1 - y) * np.log(1 - b))]
        for name, x0, x1 in tests:
            years = pd.DataFrame({'year': sample.year, 'num': x1 - x0, 'den': 1}).groupby('year').sum()
            for block in (3, 5):
                picks = circular_blocks(len(years), block, N_INFERENCE, random_generator(4, int(h), block))
                lo, hi = rate_interval(years.num.to_numpy(), years.den.to_numpy(), picks)
                rows.append(dict(horizon=h, score=name, block=block, n=len(y), events=int(y.sum()),
                                 years=len(years), gap_only=x0.mean(), gap_audit=x1.mean(),
                                 difference=(x1 - x0).mean(), lower=lo, upper=hi))
        rows.append(dict(horizon=h, score='auc', block=0, n=len(y), events=int(y.sum()),
                         years=sample.year.nunique(), gap_only=auc(y, a), gap_audit=auc(y, b), difference=auc(y, b) - auc(y, a)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()
    start = time.perf_counter()
    REVIEW.mkdir(exist_ok=True)
    build()
    tasks = []
    for p, panel in enumerate(PANELS_ALL):
        e = anchors(read_panel(panel).index, WINDOW, 'M')
        tasks.extend((p, e[i:i + 16]) for i in range(0, len(e), 16))
    outputs = [[] for _ in range(5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch_outputs in enumerate(pool.map(batch, tasks), 1):
            for target, part in zip(outputs, batch_outputs):
                target.extend(part)
            if i % 20 == 0 or i == len(tasks):
                print(f'Empirical review batches {i}/{len(tasks)}', flush=True)
    paired, alternative, chronology, benchmark, future = map(pd.DataFrame, outputs)
    for name, frame in [('paired_origins', paired), ('filtered_origins', alternative), ('shuffles', chronology),
                        ('benchmarks', benchmark), ('future', future), ('inference', inference(paired)),
                        ('benchmark_scores', score_benchmarks(benchmark))]:
        frame.to_csv(REVIEW / f'{name}.csv', index=False)
    predicted = forward_predictions(future)
    predicted.to_csv(REVIEW / 'forward_predictions.csv', index=False)
    forward_scores(predicted).to_csv(REVIEW / 'forward_scores.csv', index=False)
    (REVIEW / 'empirical_run.json').write_text(json.dumps(
        dict(workers=args.workers, seed=SEED, block_draws=N_INFERENCE, shuffle_draws=N_SHUFFLE,
             bootstrap_draws=N_BOOTSTRAP, random_episodes=N_RANDOM, seconds=time.perf_counter() - start), indent=2) + '\n')


if __name__ == '__main__':
    main()
