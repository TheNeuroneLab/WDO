"""Check every non-overlapping ten-day phase at U.S. quarter ends."""

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd

from study import RESULTS, TOL, anchors, build, expected_shortfall, portfolio_returns, read_panel, scan, scenario_losses

HORIZON = 10
BUDGET = 21
WINDOW = 756
ALPHA = .025


def phase_scan(losses, horizon, budget, phases):
    # With a one-day episode a single scenario can disappear. For k >= 2,
    # touching k successive disjoint horizon blocks costs (k-2)*horizon+2 days.
    max_touched = 1 if budget == 1 else 2 + (budget - 2) // horizon
    for phase in phases:
        sampled = losses[phase::horizon]
        scores = expected_shortfall(sampled, ALPHA)
        order = np.argsort(scores, kind='stable')
        exact, _ = scan(sampled, 1, ALPHA, np.arange(1, max_touched + 1))
        panels = [entry[:len(sampled) - length + 1] for length, entry in enumerate(exact, 1)]
        worst = max(np.max(panel[:, order[0]] - panel.min(axis=1)) for panel in panels)
        yield phase, len(sampled), float(100 * (scores[order[1]] - scores[order[0]])), float(100 * worst)


def verify_deletion_family():
    cases = 0
    for days in (31, 83):
        for h in (1, 2, 5, 10):
            for budget in (1, 2, 5, 10, 12, 21):
                k_max = 1 if budget == 1 else 2 + (budget - 2) // h
                for phase in range(h):
                    starts = np.arange(phase, days - h + 1, h)
                    explicit = set()
                    for length in range(1, budget + 1):
                        for start in range(days - length + 1):
                            hit = np.flatnonzero((starts + h > start) & (starts < start + length))
                            if hit.size:
                                explicit.add(tuple(hit))
                    reduced = {tuple(range(i, i + length))
                               for length in range(1, min(k_max, len(starts)) + 1)
                               for i in range(len(starts) - length + 1)}
                    assert explicit == reduced
                    cases += 1
    return cases


def worker(ends):
    frame = read_panel('US industries')
    losses = scenario_losses(portfolio_returns(frame, .20), HORIZON)
    rows = []
    for end in ends:
        begin = end + 1 - WINDOW
        x = losses[begin:end + 2 - HORIZON]
        for phase, count, gap, regret in phase_scan(x, HORIZON, BUDGET, range(HORIZON)):
            rows.append({'date': frame.index[end], 'phase': phase, 'scenarios': count,
                         'runner_gap_bp': gap, 'worst_reversal_bp': regret,
                         'reversal': regret > TOL * 100, 'reversal_5bp': regret >= 5 - TOL * 100})
    return rows


def disjoint_formation_windows():
    decisions = pd.read_csv(RESULTS / 'decisions.csv.gz', low_memory=False,
                            parse_dates=['date', 'start'])
    primary = decisions[(decisions.panel == 'US industries') & (decisions.spec == 'main')
                        & (decisions.budget == BUDGET)]
    rows = []
    for horizon, group in primary.groupby('horizon'):
        group = group.sort_values('date')
        for offset in range(36):
            previous_end = pd.Timestamp.min
            for window in group.iloc[offset:].itertuples():
                if window.start > previous_end:
                    rows.append({'horizon': horizon, 'offset': offset, 'date': window.date,
                                 'start': window.start, 'reversal': window.reversal,
                                 'reversal_5bp': window.reversal_5bp,
                                 'eligible_5bp': window.runner_gap_bp >= 5})
                    previous_end = window.date
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / 'disjoint_formation.csv', index=False)
    summary = result.groupby(['horizon', 'offset'])[['reversal', 'reversal_5bp']].mean()
    print(summary.groupby('horizon').agg(['min', 'median', 'max']).to_string())


def main():
    print(f'Validated {verify_deletion_family()} phase deletion families by enumeration.', flush=True)
    build()
    ends = anchors(read_panel('US industries').index, WINDOW, 'Q')
    batches = [ends[i:i + 24] for i in range(0, len(ends), 24)]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows = [row for batch in pool.map(worker, batches) for row in batch]
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / 'nonoverlap_phases.csv', index=False)
    print(result.groupby('phase')[['reversal', 'reversal_5bp', 'worst_reversal_bp']].mean().to_string())
    disjoint_formation_windows()


if __name__ == '__main__':
    main()
