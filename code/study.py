from __future__ import annotations

import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
SUFFIX = '.dylib' if sys.platform == 'darwin' else '.so'
LIBRARY = ROOT / 'code' / f'scan{SUFFIX}'
SCAN = None
PANELS = {
    'US industries': ('12_Industry_Portfolios_daily_CSV.zip', '1963-07-01'),
    'Europe': ('Europe_6_Portfolios_ME_BE-ME_Daily_CSV.zip', '1990-07-01'),
    'Japan': ('Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip', '1990-07-01'),
    'Asia Pacific ex Japan': ('Asia_Pacific_ex_Japan_6_Portfolios_ME_BE-ME_Daily_CSV.zip', '1990-07-01'),
    'North America': ('North_America_6_Portfolios_ME_BE-ME_Daily_CSV.zip', '1990-07-01'),
}
ECB_PANEL = 'ECB FX'
ECB_ARCHIVE = 'ECB_eurofxref-hist.zip'
ECB_CURRENCIES = ['USD', 'JPY', 'GBP', 'CHF', 'CAD', 'AUD', 'NOK', 'SEK', 'NZD']
CUTOFF = '2025-12-31'
TOL = 1e-8  # Percentage points.
BUDGETS = (1, 5, 10, 21, 42, 63)
SEED = 28504117


@dataclass(frozen=True)
class Specification:
    name: str
    window: int = 756
    horizon: int = 1
    alpha: float = 0.025
    sleeve: float = 0.20
    max_budget: int = 63
    frequency: str = 'M'
    baseline_weight: int = 1
    affected_weight: int = 0


def build():
    compiler = os.environ.get('CXX', 'c++')
    mode = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
    subprocess.run([compiler, '-O3', '-std=c++17', *mode,
                    str(ROOT / 'code' / 'scan.cpp'), '-o', str(LIBRARY)], check=True)


def read_panel(panel):
    if panel == ECB_PANEL:
        return read_fx()
    filename, begin = PANELS[panel]
    with zipfile.ZipFile(DATA / filename) as archive:
        lines = archive.read(archive.namelist()[0]).decode('latin-1').splitlines()
    title = next(i for i, line in enumerate(lines) if 'Value Weighted Returns' in line)
    header = next(i for i in range(title + 1, title + 5) if lines[i].lstrip().startswith(','))
    records = [lines[header]]
    for line in lines[header + 1:]:
        if not re.match(r'^\s*\d{8}\s*,', line):
            break
        records.append(line)
    frame = pd.read_csv(io.StringIO('\n'.join(records)), index_col=0)
    frame.columns = frame.columns.str.strip()
    frame.index = pd.to_datetime(frame.index.astype(str), format='%Y%m%d')
    frame = frame.loc[begin:CUTOFF]
    frame = frame.replace([-99.99, -999], np.nan)
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f'Unexpected date ordering in {panel}')
    if frame.empty or frame.isna().any().any() or (frame <= -100).any().any():
        raise ValueError(f'Check analysis dates, returns and missing values in {panel}')
    return frame


def read_fx():
    with zipfile.ZipFile(DATA / ECB_ARCHIVE) as archive:
        with archive.open('eurofxref-hist.csv') as source:
            quotes = pd.read_csv(source, usecols=['Date', *ECB_CURRENCIES],
                                 index_col='Date', parse_dates=True, na_values=['N/A'])
    quotes = quotes.sort_index().loc[:CUTOFF, ECB_CURRENCIES]
    if (quotes.empty or not quotes.index.is_unique or quotes.isna().any().any()
            or (quotes <= 0).any().any()):
        raise ValueError('Check ECB quote coverage and report dates before constructing returns.')
    # ECB quotes are units of foreign currency per euro. An unhedged foreign
    # currency holding has EUR value proportional to the reciprocal quote.
    return (100.0 * (quotes.shift() / quotes - 1.0)).iloc[1:]


def portfolio_returns(frame, sleeve):
    components = frame.to_numpy(dtype=np.float64)
    return (1.0 - sleeve) * components.mean(axis=1, keepdims=True) + sleeve * components


def scenario_losses(returns, horizon):
    if horizon == 1:
        return -returns
    blocks = np.lib.stride_tricks.sliding_window_view(returns, horizon, axis=0)
    return -100.0 * (np.prod(1.0 + blocks / 100.0, axis=-1) - 1.0)


def expected_shortfall(losses, alpha):
    mass = alpha * len(losses)
    whole = int(mass)
    ordered = np.sort(losses, axis=0)[::-1]
    fractional = (mass - whole) * ordered[whole] if whole < len(ordered) else 0.0
    return (ordered[:whole].sum(axis=0) + fractional) / mass


def scan(losses, horizon, alpha, lengths, with_frozen=False, baseline_weight=1, affected_weight=0):
    global SCAN
    if SCAN is None:
        SCAN = ctypes.CDLL(str(LIBRARY)).scan_episodes
        SCAN.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         ctypes.c_double, ctypes.c_void_p, ctypes.c_int,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        SCAN.restype = None
    losses = np.ascontiguousarray(losses, dtype=np.float64)
    lengths = np.ascontiguousarray(lengths, dtype=np.intc)
    days = len(losses) + horizon - 1
    portfolios = losses.shape[1]
    if np.max(lengths) + horizon - 1 >= len(losses):
        raise ValueError('The deletion budget must leave at least one scenario.')
    if not 0 <= affected_weight < baseline_weight:
        raise ValueError('Episode weight must be nonnegative and below the baseline weight.')
    exact = np.empty((len(lengths), days, portfolios), dtype=np.float64)
    frozen = np.empty_like(exact) if with_frozen else None
    SCAN(losses.ctypes.data, days, horizon, portfolios, alpha, lengths.ctypes.data,
         len(lengths), exact.ctypes.data, frozen.ctypes.data if with_frozen else None,
         baseline_weight, affected_weight)
    return exact, frozen


def verify_scan():
    rng = np.random.default_rng(SEED)
    comparisons = 0
    weighted_comparisons = 0
    max_error = 0.0
    weighted_max_error = 0.0
    for case in range(250):
        days = int(rng.integers(30, 111))
        horizon = int(rng.choice([1, 2, 5, 10]))
        alpha = float(rng.choice([0.01, 0.025, 0.05, 0.125, 0.31, 0.91]))
        lengths = sorted(set([1, 2, 7, int(rng.integers(8, days - 2 * horizon + 1))]))
        losses = rng.normal(size=(days - horizon + 1, 4))
        if case % 2 == 0:
            losses = losses.round(1)
        exact, frozen = scan(losses, horizon, alpha, lengths, with_frozen=True)
        affected = 1 + case % 3
        weighted, weighted_frozen = scan(losses, horizon, alpha, lengths, with_frozen=True,
                                          baseline_weight=4, affected_weight=affected)
        ranked = np.sort(losses, axis=0)[::-1]
        q = ranked[int(np.ceil(alpha * len(losses))) - 1]
        for i, length in enumerate(lengths):
            for start in range(days - length + 1):
                ends_before = np.arange(len(losses)) + horizon <= start
                starts_after = np.arange(len(losses)) >= start + length
                kept = losses[ends_before | starts_after]
                target = expected_shortfall(kept, alpha)
                reference = q + np.maximum(kept - q, 0).mean(axis=0) / alpha
                removed = len(losses) - len(kept)
                ranked_kept = np.sort(kept, axis=0)[::-1]
                q_kept = ranked_kept[int(np.ceil(alpha * len(kept))) - 1]
                bound = max(alpha, 1 - alpha) * removed / (alpha * len(kept)) * np.abs(q_kept - q)
                np.testing.assert_allclose(exact[i, start], target, atol=1e-11, rtol=0)
                np.testing.assert_allclose(frozen[i, start], reference, atol=1e-11, rtol=0)
                if np.any(exact[i, start] > frozen[i, start] + 1e-11):
                    raise AssertionError('The frozen threshold must upper-bound scenario ES.')
                if np.any(frozen[i, start] - exact[i, start] > bound + 1e-11):
                    raise AssertionError('The quantile displacement must bound the frozen-threshold gap.')
                max_error = max(max_error, float(np.max(np.abs(exact[i, start] - target))))
                replicated = np.repeat(losses, np.where(ends_before | starts_after, 4, affected), axis=0)
                weighted_target = expected_shortfall(replicated, alpha)
                weighted_reference = q + np.maximum(replicated - q, 0).mean(axis=0) / alpha
                np.testing.assert_allclose(weighted[i, start], weighted_target, atol=1e-11, rtol=0)
                np.testing.assert_allclose(weighted_frozen[i, start], weighted_reference, atol=1e-11, rtol=0)
                weighted_max_error = max(weighted_max_error,
                                         float(np.max(np.abs(weighted[i, start] - weighted_target))))
                comparisons += len(target)
                weighted_comparisons += len(weighted_target)
    return {'verification_cases': 250, 'verified_portfolio_episode_scores': comparisons,
            'verification_max_abs_error_pp': max_error,
            'verified_weighted_episode_scores': weighted_comparisons,
            'weighted_verification_max_abs_error_pp': weighted_max_error}


def anchors(index, window, frequency):
    periods = index.to_period(frequency)
    ends = np.flatnonzero(np.r_[periods[1:] != periods[:-1], True])
    return ends[ends >= window - 1]


def audit_window(losses, dates, spec, names, report_pairs):
    h = spec.horizon
    base = expected_shortfall(losses, spec.alpha)
    order = np.argsort(base, kind='stable')
    winner, runner = order[:2]
    n = len(dates)
    lengths = np.arange(1, spec.max_budget + 1)
    exact, frozen = scan(losses, h, spec.alpha, lengths, with_frozen=report_pairs,
                         baseline_weight=spec.baseline_weight, affected_weight=spec.affected_weight)
    regret = base - base.min()
    possible = regret <= TOL
    worst_winner = (0.0, 0, 0, winner, 0.0)
    frozen_regret = 0.0
    initial_ties = int(possible.sum())
    better, worse = np.triu_indices(len(names), k=1)
    better, worse = order[better], order[worse]
    pair_gap = base[worse] - base[better]
    pair_reversal = np.full(len(pair_gap), -np.inf)
    pair_reversal_frozen = pair_reversal.copy()
    component_min = base.copy()
    component_max = base.copy()
    first_reversal = 0
    records = []
    for row, b in enumerate(lengths):
        panel = exact[row, :n - b + 1]
        minimum = panel.min(axis=1, keepdims=True)
        relative = panel - minimum
        regret = np.maximum(regret, relative.max(axis=0))
        possible |= np.any(relative <= TOL, axis=0)
        k = int(np.argmax(relative[:, winner]))
        gain = float(relative[k, winner])
        if gain > worst_winner[0] + TOL:
            candidate = int(np.argmin(panel[k]))
            worst_winner = (gain, k, int(b), candidate, float(base[candidate] - base[winner]))
        if first_reversal == 0 and worst_winner[0] > TOL:
            first_reversal = int(b)
        if report_pairs:
            component_min = np.minimum(component_min, panel.min(axis=0))
            component_max = np.maximum(component_max, panel.max(axis=0))
            approx = frozen[row, :n - b + 1]
            frozen_regret = max(frozen_regret, float(np.max(approx[:, winner] - approx.min(axis=1))))
            pair_reversal = np.maximum(pair_reversal, (panel[:, better] - panel[:, worse]).max(axis=0))
            pair_reversal_frozen = np.maximum(pair_reversal_frozen,
                                              (approx[:, better] - approx[:, worse]).max(axis=0))
        if b not in BUDGETS:
            continue
        gain, start, duration, alternative, challenger_gap = worst_winner
        safe = int(np.argmin(regret))
        record = {
            'budget': int(b), 'winner': names[winner], 'runner_up': names[runner],
            'runner_gap_bp': 100 * (base[runner] - base[winner]),
            'winner_es_bp': 100 * base[winner], 'initial_ties': initial_ties,
            'reversal': gain > TOL, 'worst_reversal_bp': 100 * gain,
            'reversal_5bp': gain >= 0.05 - TOL, 'reversal_10bp': gain >= 0.10 - TOL,
            'first_reversal': first_reversal, 'possible_winners': int(possible.sum()),
            'possible_winner_names': '|'.join(np.asarray(names)[possible]),
            'minimax': names[safe], 'minimax_regret_bp': 100 * regret[safe],
            'minimax_base_penalty_bp': 100 * (base[safe] - base[winner]),
            'challenger': names[alternative], 'challenger_gap_bp': 100 * challenger_gap,
            'episode_start': dates[start] if duration else pd.NaT,
            'episode_end': dates[start + duration - 1] if duration else pd.NaT,
            'episode_length': duration,
        }
        if report_pairs:
            eligible = pair_gap > TOL
            flipped = pair_reversal > TOL
            frozen_flipped = pair_reversal_frozen > TOL
            independent_flipped = component_max[better] - component_min[worse] > TOL
            record.update({
                'pairs': int(eligible.sum()), 'pairs_reversed': int((eligible & flipped).sum()),
                'frozen_false_negatives': int((eligible & flipped & ~frozen_flipped).sum()),
                'frozen_false_positives': int((eligible & ~flipped & frozen_flipped).sum()),
                'separate_envelope_only': int((eligible & ~flipped & independent_flipped).sum()),
                'separate_envelope_winner_reversal': bool(component_max[winner] - component_min[order[1:]].min() > TOL),
                'frozen_winner_reversal': frozen_regret > TOL,
                'frozen_worst_reversal_bp': 100 * frozen_regret,
            })
        records.append(record)
    return records


def permutation_reference(losses, alpha, count, rng):
    winner = int(expected_shortfall(losses, alpha).argmin())
    exact, _ = scan(losses, 1, alpha, [21])
    observed = exact[0, :len(losses) - 20]
    observed_regret = 100 * np.max(observed[:, winner] - observed.min(axis=1))
    null = np.empty(count)
    for i in range(count):
        permuted = losses[rng.permutation(len(losses))]
        exact, _ = scan(permuted, 1, alpha, [21])
        panel = exact[0, :len(losses) - 20]
        null[i] = 100 * np.max(panel[:, winner] - panel.min(axis=1))
    return {
        'observed_bp': float(observed_regret), 'null_mean_bp': float(null.mean()),
        'null_median_bp': float(np.median(null)), 'null_q95_bp': float(np.quantile(null, .95)),
        'null_reversal_prob': float(np.mean(null > 100 * TOL)),
        'observed_reversal': bool(observed_regret > 100 * TOL),
        'null_5bp_prob': float(np.mean(null >= 5 - 100 * TOL)),
        'observed_5bp_reversal': bool(observed_regret >= 5 - 100 * TOL),
        'reference_p': (1 + int((null >= observed_regret - 100 * TOL).sum())) / (count + 1),
        'permutations': count,
    }


def process_batch(task):
    panel, spec, ends, perm_count = task
    frame = read_panel(panel)
    returns = portfolio_returns(frame, spec.sleeve)
    loss_paths = scenario_losses(returns, spec.horizon)
    quarter_ends = set(anchors(frame.index, spec.window, 'Q')) if perm_count else set()
    names = list(frame.columns)
    decisions, permutes, future = [], [], []
    for end in ends:
        start = end + 1 - spec.window
        stop_scenarios = end + 2 - spec.horizon
        losses = loss_paths[start:stop_scenarios]
        dates = frame.index[start:end + 1]
        base_meta = {'panel': panel, 'spec': spec.name, 'horizon': spec.horizon,
                     'date': dates[-1], 'start': dates[0]}
        records = audit_window(losses, dates, spec, names, report_pairs=spec.name == 'main')
        decisions.extend(dict(base_meta, **row) for row in records)
        if end in quarter_ends:
            panel_index = [*PANELS, ECB_PANEL].index(panel)
            rng = np.random.default_rng(np.random.SeedSequence([SEED, panel_index, int(end)]))
            permutes.append(dict(base_meta, **permutation_reference(losses, spec.alpha, perm_count, rng)))
        if spec.name == 'main' and dates[-1].month == 12:
            # Hold the decision fixed for the next calendar year and use only paths in that year.
            next_year = str(dates[-1].year + 1)
            if next_year <= CUTOFF[:4]:
                future_dates = frame.loc[next_year].index
                first = frame.index.get_loc(future_dates[0])
                last = frame.index.get_loc(future_dates[-1])
                forward_es = expected_shortfall(loss_paths[first:last + 2 - spec.horizon], spec.alpha)
                chosen = next(row for row in records if row['budget'] == 21)
                naive, robust = chosen['winner'], chosen['minimax']
                future.append(dict(base_meta, next_year=int(next_year),
                                   winner=naive, minimax=robust,
                                   winner_es_bp=float(100 * forward_es[names.index(naive)]),
                                   minimax_es_bp=float(100 * forward_es[names.index(robust)])))
    return decisions, permutes, future


STRESS = .06
DF = 6
MU = np.array([[.15, .10, .05, 0.0], [.10, .26, .42, .58]])
VOL = np.array([.85, 2.45])
IDIO = .40


def population_es(alpha=.025):
    probabilities = np.array([1 - STRESS, STRESS])
    scale = np.sqrt(VOL**2 + IDIO**2)
    es = []
    for j in range(MU.shape[1]):
        def tail_mass(q):
            return np.dot(probabilities, student_t.sf((q - MU[:, j]) / scale, DF))
        q = brentq(lambda q: tail_mass(q) - alpha, -20.0, 20.0)
        z = (q - MU[:, j]) / scale
        t_first_moment = (DF + z**2) / (DF - 1) * student_t.pdf(z, DF)
        tail_loss = MU[:, j] * student_t.sf(z, DF) + scale * t_first_moment
        es.append(float(np.dot(probabilities, tail_loss) / alpha))
    return es


def perturbation_summary(losses, winner):
    exact, _ = scan(losses, 1, .025, np.arange(1, 22))
    entries = [panel[:len(losses) - b + 1] for b, panel in enumerate(exact, start=1)]
    panel = np.concatenate(entries, axis=0)
    regret = panel - panel.min(axis=1, keepdims=True)
    maximum = regret.max(axis=0)
    robust = int(maximum.argmin())
    return 100 * float(maximum[winner]), robust


def simulate_batch(task):
    persistence_index, rho, begin, end, truth = task
    rows = []
    for k in range(begin, end):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 771, persistence_index, k]))
        state = np.empty(756, dtype=np.intc)
        unif = rng.random(len(state))
        state[0] = unif[0] < STRESS
        for i in range(1, len(state)):
            state[i] = unif[i] < ((1 - rho) * STRESS + rho * state[i - 1])
        common = rng.standard_normal((len(state), 1))
        idiosyncratic = rng.standard_normal((len(state), 4))
        scale = np.sqrt(rng.chisquare(DF, size=(len(state), 1)) / DF)
        losses = MU[state] + (VOL[state, None] * common + IDIO * idiosyncratic) / scale
        estimates = expected_shortfall(losses, .025)
        winner = int(estimates.argmin())
        original, original_robust = perturbation_summary(losses, winner)
        shuffled, shuffled_robust = perturbation_summary(losses[rng.permutation(len(state))], winner)
        rows.append({'rho': rho, 'replication': k, 'stress_days': int(state.sum()),
                     'winner': winner, 'winner_true_regret_bp': 100 * (truth[winner] - min(truth)),
                     'observed_regret_bp': original, 'shuffle_regret_bp': shuffled,
                     'observed_robust': original_robust, 'shuffle_robust': shuffled_robust,
                     'observed_robust_true_regret_bp': 100 * (truth[original_robust] - min(truth)),
                     'shuffled_robust_true_regret_bp': 100 * (truth[shuffled_robust] - min(truth))})
    return rows


def manifest():
    data = []
    for name, (file, _) in PANELS.items():
        frame = read_panel(name)
        data.append({'panel': name, 'file': file, 'first': str(frame.index.min().date()),
                     'last': str(frame.index.max().date()), 'sessions': len(frame),
                     'sleeves': list(frame.columns), 'sha256': hashlib.sha256((DATA / file).read_bytes()).hexdigest()})
    return data


def run_empirical(pool, permutations):
    tasks = []
    for panel in PANELS:
        specs = [Specification('main', horizon=h) for h in (1, 10)]
        if panel == 'US industries':
            for h in (1, 10):
                settings = [
                    ('short_window', {'window': 504}), ('long_window', {'window': 1260}),
                    ('tail_1pct', {'alpha': .01}), ('tail_5pct', {'alpha': .05}),
                    ('sleeve_10pct', {'sleeve': .10}), ('sleeve_40pct', {'sleeve': .40}),
                    ('quarterly_main', {}),
                ]
                specs.extend(Specification(name, horizon=h, max_budget=21, frequency='Q', **kwargs)
                             for name, kwargs in settings)
            specs.append(Specification('horizon_5', horizon=5, max_budget=21, frequency='Q'))
        dates = read_panel(panel).index
        for spec in specs:
            ends = anchors(dates, spec.window, spec.frequency)
            reference_count = permutations if spec.name == 'main' and spec.horizon == 1 else 0
            for i in range(0, len(ends), 32):
                tasks.append((panel, spec, ends[i:i + 32], reference_count))
    decisions, permutes, future = [], [], []
    for i, (decision_rows, permutation_rows, future_rows) in enumerate(pool.map(process_batch, tasks)):
        decisions.extend(decision_rows)
        permutes.extend(permutation_rows)
        future.extend(future_rows)
        if (i + 1) % 20 == 0 or i + 1 == len(tasks):
            print(f'Empirical batches {i + 1}/{len(tasks)}', flush=True)
    pd.DataFrame(decisions).to_csv(RESULTS / 'decisions.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(permutes).to_csv(RESULTS / 'chronology.csv', index=False)
    pd.DataFrame(future).to_csv(RESULTS / 'next_year.csv', index=False)
    return {'decision_budget_rows': len(decisions), 'chronology_windows': len(permutes),
            'future_years_across_panel_horizons': len(future)}


def run_simulation(pool, replications):
    truth = population_es()
    tasks = [(r, rho, begin, min(begin + 50, replications), truth)
             for r, rho in enumerate((0.0, .8, .96)) for begin in range(0, replications, 50)]
    rows = []
    for i, batch in enumerate(pool.map(simulate_batch, tasks)):
        rows.extend(batch)
        if (i + 1) % 30 == 0 or i + 1 == len(tasks):
            print(f'Simulation batches {i + 1}/{len(tasks)}', flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / 'simulation.csv', index=False)
    return {'simulation_paths': len(rows), 'population_es_percent': truth}


def run_external_fx(pool, permutations):
    frame = read_fx()
    tasks = []
    for horizon in (1, 10):
        spec = Specification('main', horizon=horizon)
        ends = anchors(frame.index, spec.window, spec.frequency)
        perm_count = permutations if horizon == 1 else 0
        tasks.extend((ECB_PANEL, spec, ends[i:i + 24], perm_count)
                     for i in range(0, len(ends), 24))
    decisions, permutes, future = [], [], []
    for decision_rows, permutation_rows, future_rows in pool.map(process_batch, tasks):
        decisions.extend(decision_rows)
        permutes.extend(permutation_rows)
        future.extend(future_rows)
    pd.DataFrame(decisions).to_csv(RESULTS / 'fx_decisions.csv.gz', index=False,
                                  compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(permutes).to_csv(RESULTS / 'fx_chronology.csv', index=False)
    pd.DataFrame(future).to_csv(RESULTS / 'fx_next_year.csv', index=False)
    return {'external_fx': {'panel': ECB_PANEL, 'file': ECB_ARCHIVE,
                            'source': 'https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip',
                            'sha256': hashlib.sha256((DATA / ECB_ARCHIVE).read_bytes()).hexdigest(),
                            'first': str(frame.index.min().date()), 'last': str(frame.index.max().date()),
                            'sessions': len(frame), 'sleeves': list(frame.columns),
                            'decision_budget_rows': len(decisions), 'chronology_windows': len(permutes),
                            'future_years_across_horizons': len(future)}}


def run_episode_weights(pool):
    tasks = []
    for panel in ('US industries', ECB_PANEL):
        dates = read_panel(panel).index
        for horizon in (1, 10):
            for weight in (1, 2, 3):
                spec = Specification(f'weight_{25 * weight}', horizon=horizon, max_budget=21,
                                     baseline_weight=4, affected_weight=weight)
                ends = anchors(dates, spec.window, spec.frequency)
                tasks.extend((panel, spec, ends[i:i + 32], 0) for i in range(0, len(ends), 32))
    decisions = []
    for rows, _, _ in pool.map(process_batch, tasks):
        decisions.extend(rows)
    pd.DataFrame(decisions).to_csv(RESULTS / 'episode_weights.csv.gz', index=False,
                                  compression={'method': 'gzip', 'mtime': 0})
    return {'episode_weight_budget_rows': len(decisions)}


def main():
    parser = argparse.ArgumentParser(description='Replicate the historical episode-deletion study.')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--permutations', type=int, default=199)
    parser.add_argument('--replications', type=int, default=10000)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    start = time.perf_counter()
    build()
    verification = verify_scan()
    print(json.dumps(verification), flush=True)
    if args.verify_only:
        return
    RESULTS.mkdir(exist_ok=True)
    metadata = {'seed': SEED, 'workers': args.workers, 'permutations_per_window': args.permutations,
                'replications_per_model': args.replications, 'python': platform.python_version(),
                'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                'platform': platform.platform(), 'data': manifest(), **verification}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        metadata.update(run_empirical(pool, args.permutations))
        metadata.update(run_simulation(pool, args.replications))
        metadata.update(run_external_fx(pool, args.permutations))
        metadata.update(run_episode_weights(pool))
    metadata['runtime_seconds'] = round(time.perf_counter() - start, 2)
    (RESULTS / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
