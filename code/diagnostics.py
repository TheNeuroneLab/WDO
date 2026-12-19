"""Exact menu, matched-deletion, and episode-separation diagnostics."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from math import comb
import os
import time

import numpy as np
import pandas as pd

from study import (ECB_PANEL, RESULTS, SEED, TOL, anchors, build, expected_shortfall,
                   portfolio_returns, read_panel, scan, scenario_losses)

PANELS = ('US industries', ECB_PANEL)
WINDOW = 756
ALPHA = 0.025
BUDGET = 21
MATERIAL = .05  # Percentage points, or five basis points.
SEPARATION = 63
MATCHED_COUNTS = (10, 15, 21, 30)
CRISES = (
    ('1987-10-01', '1987-10-30'),
    ('2008-09-01', '2009-03-31'),
    ('2020-02-20', '2020-04-30'),
)


def count_menus(base, upper):
    """All arguments are in the same ascending full-history ES order."""
    outcomes = []
    for size in range(2, len(base) + 1):
        slots = size - 1
        any_count = material_count = both_count = eligible = 0
        regret_sum = 0.0
        for winner in range(len(base) - slots):
            challengers = upper[winner, winner + 1:]
            separated = challengers[base[winner + 1:] - base[winner] >= MATERIAL - TOL]
            menus = comb(len(challengers), slots)
            qualified = comb(len(separated), slots)
            any_count += menus - comb(int(np.sum(challengers <= TOL)), slots)
            material_count += menus - comb(int(np.sum(challengers < MATERIAL - TOL)), slots)
            both_count += qualified - comb(int(np.sum(separated < MATERIAL - TOL)), slots)
            eligible += qualified
            # The rth ordered advantage is the maximum of exactly C(r-1, slots-1)
            # subsets of challenger ranks. Identical advantages can share a value.
            sorted_regret = np.sort(np.maximum(challengers, 0.0))
            regret_sum += sum(value * comb(rank, slots - 1)
                              for rank, value in enumerate(sorted_regret) if rank >= slots - 1)
        n = comb(len(base), size)
        outcomes.append({'menu_size': size, 'menus': n, 'reversals': any_count,
                         'material_reversals': material_count, 'eligible_menus': eligible,
                         'double_margin_reversals': both_count,
                         'mean_worst_regret_bp': 100 * regret_sum / n})
    return outcomes


def stress_masks(dates, core_returns):
    crisis = np.zeros(len(dates), dtype=bool)
    for first, last in CRISES:
        crisis |= (dates >= first) & (dates <= last)
    most_volatile = np.convolve(core_returns**2, np.ones(BUDGET), mode='valid').argmax()
    volatility = np.zeros(len(dates), dtype=bool)
    volatility[most_volatile:most_volatile + BUDGET] = True
    masks = np.column_stack((crisis, volatility))
    return np.vstack((np.zeros((1, masks.shape[1]), dtype=int), np.cumsum(masks, axis=0)))


def menu_and_witness_diagnostics(losses, horizon, prefix):
    n = len(losses) + horizon - 1
    raw_baseline = expected_shortfall(losses, ALPHA)
    order = np.argsort(raw_baseline, kind='stable')
    baseline = raw_baseline[order]
    earlier, later = np.triu_indices(len(order), k=1)
    upper = np.zeros((len(order), len(order)))
    worst_pair = baseline[earlier] - baseline[later]
    gains = np.zeros(3)  # unrestricted, named dates protected, local volatility protected
    earliest_end, latest_start = n + 1, -1
    first_material = 0
    exact, _ = scan(losses[:, order], horizon, ALPHA, np.arange(1, BUDGET + 1))

    for length, values in enumerate(exact, start=1):
        returns = values[:n - length + 1]
        worst_pair = np.maximum(worst_pair, (returns[:, earlier] - returns[:, later]).max(axis=0))
        advantage = returns[:, 0] - returns.min(axis=1)
        starts = np.arange(len(returns))
        left = np.maximum(0, starts - horizon + 1)
        right = np.minimum(n, starts + length + horizon - 1)
        protected = prefix[right] - prefix[left] > 0
        kept_advantage = np.where(protected, 0, advantage[:, None])
        gains[0] = max(gains[0], float(advantage.max()))
        gains[1:] = np.maximum(gains[1:], kept_advantage.max(axis=0))
        material = advantage >= MATERIAL - TOL
        if material.any():
            first_material = first_material or length
            earliest_end = min(earliest_end, int(right[material].min()))
            latest_start = max(latest_start, int(left[material].max()))

    upper[earlier, later] = worst_pair
    menus = count_menus(baseline, upper)
    return menus, {
        'original_gap_bp': 100 * (baseline[1] - baseline[0]),
        'worst_regret_bp': 100 * gains[0], 'named_crises_protected_bp': 100 * gains[1],
        'local_volatility_protected_bp': 100 * gains[2], 'first_material_sessions': first_material,
        'witness_gap_sessions': max(0, latest_start - earliest_end) if first_material else -1,
        'disjoint_material_witnesses': first_material > 0 and latest_start >= earliest_end,
        'separated_material_witnesses': first_material > 0 and latest_start - earliest_end >= SEPARATION,
    }


def matched_deletions(losses):
    """Each row now indexes an aligned end date for either loss horizon."""
    baseline = expected_shortfall(losses, ALPHA)
    winner, runner = np.argsort(baseline, kind='stable')[:2]
    if baseline[winner] <= 0:
        raise ValueError('The relative comparison requires positive baseline ES.')
    relative_threshold = .01 * baseline[winner]
    exact, _ = scan(losses, 1, ALPHA, MATCHED_COUNTS)
    records = []
    for d, arr in zip(MATCHED_COUNTS, exact):
        values = arr[:len(losses) - d + 1]
        gain = float(np.max(values[:, winner] - values.min(axis=1)))
        gap = baseline[runner] - baseline[winner]
        records.append({'affected_scenarios': d, 'worst_regret_bp': 100 * gain,
                        'original_gap_bp': 100 * gap, 'winner_es_bp': 100 * baseline[winner],
                        'reversal': gain > TOL, 'material_5bp': gain >= MATERIAL - TOL,
                        'relative_material': gain >= relative_threshold - TOL,
                        'relative_eligible': gap >= relative_threshold - TOL})
    return records


def process_batch(task):
    panel, ends = task
    frame = read_panel(panel)
    returns = portfolio_returns(frame, .20)
    core = frame.to_numpy(dtype=np.float64).mean(axis=1)
    losses = {h: scenario_losses(returns, h) for h in (1, 10)}
    menu_rows, witness_rows, matched_rows = [], [], []
    for end in ends:
        begin = end + 1 - WINDOW
        dates = frame.index[begin:end + 1]
        prefix = stress_masks(dates, core[begin:end + 1])
        for h, panel_losses in losses.items():
            current = panel_losses[begin:end + 2 - h]
            info = {'panel': panel, 'date': dates[-1], 'horizon': h}
            menu, witnesses = menu_and_witness_diagnostics(current, h, prefix)
            menu_rows.extend(dict(info, **r) for r in menu)
            witness_rows.append(dict(info, **witnesses))
            # The one-day library starts nine dates later so both libraries
            # index the same ten-day scenario end dates and have 747 losses.
            matched = current[9:] if h == 1 else current
            matched_rows.extend(dict(info, **r) for r in matched_deletions(matched))
    return menu_rows, witness_rows, matched_rows


def verify_menu_count():
    rng = np.random.default_rng(SEED)
    checked = 0
    for trial in range(80):
        n = int(rng.integers(3, 10))
        scenarios = rng.normal(3.0, .1, size=(int(rng.integers(2, 20)), n))
        if trial % 2 == 0:
            scenarios = scenarios.round(2)
        order = np.argsort(scenarios[0], kind='stable')
        scenarios = scenarios[:, order]
        differences = scenarios[:, :, None] - scenarios[:, None, :]
        exact = count_menus(scenarios[0], differences.max(axis=0))
        for row in exact:
            direct = []
            for menu in combinations(range(n), row['menu_size']):
                values = scenarios[:, menu]
                gain = float(np.max(values[:, 0] - values.min(axis=1)))
                direct.append((gain, values[0, 1] - values[0, 0]))
            gains, gaps = np.asarray(direct).T
            eligible = gaps >= MATERIAL - TOL
            material = gains >= MATERIAL - TOL
            assert row['menus'] == len(gains)
            assert row['reversals'] == np.sum(gains > TOL)
            assert row['material_reversals'] == material.sum()
            assert row['eligible_menus'] == eligible.sum()
            assert row['double_margin_reversals'] == np.sum(eligible & material)
            np.testing.assert_allclose(row['mean_worst_regret_bp'], 100 * gains.mean(), atol=1e-10)
            checked += len(direct)
    return checked


def verify_matched_calendar():
    checked = 0
    for days in (41, 83):
        for horizon in (1, 5, 10):
            starts = np.arange(days - horizon + 1)
            for d in MATCHED_COUNTS:
                for first in range(len(starts) - d + 1):
                    date_start = first + horizon - 1
                    date_end = first + d - 1
                    affected = starts[(starts <= date_end) & (starts + horizon - 1 >= date_start)]
                    np.testing.assert_array_equal(affected, np.arange(first, first + d))
                    checked += 1
    return checked


def verify_against_primary(menu_rows, witness_rows):
    equity = pd.read_csv(RESULTS / 'decisions.csv.gz', low_memory=False)
    equity = equity[(equity.panel == PANELS[0]) & (equity.spec == 'main') & (equity.budget == BUDGET)]
    fx = pd.read_csv(RESULTS / 'fx_decisions.csv.gz', low_memory=False)
    combined = pd.concat([equity, fx[fx.budget == BUDGET]], ignore_index=True)
    keys = ['panel', 'date', 'horizon']
    assert len(combined) == len(witness_rows)
    combined['date'] = pd.to_datetime(combined.date)
    witnesses = pd.DataFrame(witness_rows).merge(combined, on=keys, validate='one_to_one')
    np.testing.assert_allclose(witnesses.worst_regret_bp, witnesses.worst_reversal_bp, atol=1e-6)
    assert ((witnesses.worst_regret_bp + 1e-6 >= witnesses.local_volatility_protected_bp)
            & (witnesses.worst_regret_bp + 1e-6 >= witnesses.named_crises_protected_bp)).all()
    full = pd.DataFrame(menu_rows)
    full = full[full.menus == 1].merge(witnesses, on=keys, validate='one_to_one')
    assert (full.reversals == full.reversal).all()
    assert (full.material_reversals == full.reversal_5bp).all()
    assert (full.eligible_menus == (full.runner_gap_bp >= 5 - 1e-6)).all()


def main():
    start = time.perf_counter()
    verified = verify_menu_count()
    matched_cases = verify_matched_calendar()
    build()
    tasks = []
    for panel in PANELS:
        ends = anchors(read_panel(panel).index, WINDOW, 'M')
        tasks.extend((panel, ends[i:i + 24]) for i in range(0, len(ends), 24))
    menu_rows, witness_rows, matched_rows = [], [], []
    workers = os.cpu_count()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (menu, witness, matched) in enumerate(pool.map(process_batch, tasks)):
            menu_rows.extend(menu)
            witness_rows.extend(witness)
            matched_rows.extend(matched)
            if (i + 1) % 12 == 0 or i + 1 == len(tasks):
                print(f'Diagnostic batches {i + 1}/{len(tasks)}', flush=True)
    verify_against_primary(menu_rows, witness_rows)
    for name, rows in [('menu_size', menu_rows), ('episode_robustness', witness_rows),
                       ('matched_deletions', matched_rows)]:
        pd.DataFrame(rows).to_csv(RESULTS / f'{name}.csv', index=False)
    meta = {'workers': workers, 'menu_random_cases': 80, 'verified_menus': verified,
            'verified_calendar_alignments': matched_cases,
            'menu_summary_rows': len(menu_rows), 'witness_rows': len(witness_rows),
            'matched_deletion_rows': len(matched_rows),
            'runtime_seconds': round(time.perf_counter() - start, 2)}
    (RESULTS / 'diagnostics_run.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()
