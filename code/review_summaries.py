"""Dependence-aware summaries and cross-checks for the review experiments."""

import json

import numpy as np
import pandas as pd

from review_common import PANELS_ALL, REVIEW, circular_blocks, random_generator, rate_interval
from study import RESULTS, TOL

REPS = 9999


def filtered_intervals(frame):
    rows = []
    for p, panel in enumerate(PANELS_ALL):
        sample = frame[frame.panel == panel].pivot(index='date', columns='horizon').sort_index()
        gap1, gap10 = [sample['filtered_gap_bp'][h].to_numpy() for h in (1, 10)]
        reg1, reg10 = [sample['filtered_regret_bp'][h].to_numpy() for h in (1, 10)]
        original1, original10 = [sample['regret_bp'][h].to_numpy() for h in (1, 10)]
        gap_original = sample['gap_bp'].min(axis=1).to_numpy()
        initial = np.minimum(gap1, gap10) >= 5 - 100 * TOL
        all_four = initial & (gap_original >= 5 - 100 * TOL)
        one, ten = [(x >= 5 - 100 * TOL).astype(int) for x in (reg1, reg10)]
        original_one, original_ten = [(x >= 5 - 100 * TOL).astype(int) for x in (original1, original10)]
        variants = [('filtered_unconditional_5bp', one, ten, np.ones(len(sample), dtype=bool)),
                    ('filtered_common_eligible_5bp', one, ten, initial),
                    ('filtered_four_way_5bp', one, ten, all_four),
                    ('historical_four_way_5bp', original_one, original_ten, all_four),
                    ('filtered_common_regret_bp', reg1, reg10, initial)]
        for block in (24, 36, 48, 60):
            picks = circular_blocks(len(sample), block, REPS, random_generator(50, p, block))
            for name, a, b, mask in variants:
                for contrast, value in [('1', a), ('10', b), ('10-1', b - a)]:
                    num = value * mask
                    lo, hi = rate_interval(num, mask, picks)
                    rows.append(dict(panel=panel, block=block, estimand=name, contrast=contrast,
                                     origins=len(sample), eligible=mask.sum(),
                                     point=num.sum() / mask.sum(), lower=lo, upper=hi))
    return pd.DataFrame(rows)


def chronology_intervals(frame):
    rows = []
    for p, panel in enumerate(PANELS_ALL):
        for h in (1, 10):
            sample = frame[(frame.panel == panel) & (frame.horizon == h)].sort_values('date')
            for block in (8, 12, 16, 20):
                picks = circular_blocks(len(sample), block, REPS, random_generator(51, p, h, block))
                for kind in ('day', 'formed') if h == 10 else ('day',):
                    ref = sample[f'{kind}_null_mean_bp']
                    delta = (sample.observed_bp - ref).to_numpy()
                    lo, hi = rate_interval(delta, np.ones(len(delta)), picks)
                    rows.append(dict(panel=panel, horizon=h, block_quarters=block, shuffle=kind,
                                     origins=len(sample), observed_bp=sample.observed_bp.mean(), null_bp=ref.mean(),
                                     difference_bp=delta.mean(), lower_bp=lo, upper_bp=hi,
                                     small_reference_probability=(sample[f'{kind}_p'] <= .05).mean()))
    return pd.DataFrame(rows)


def crosscheck(paired, continuous):
    primary = pd.concat([pd.read_csv(RESULTS / filename, low_memory=False)
                         for filename in ['decisions.csv.gz', 'fx_decisions.csv.gz']], ignore_index=True)
    primary = primary[(primary.spec == 'main') & (primary.budget == 21)]
    length = len(primary)
    merged = primary.merge(paired, on=['panel', 'date'], validate='many_to_one')
    assert len(merged) == length == 2 * len(paired), (length, len(merged))
    for h in (1, 10):
        sub = merged[merged.horizon == h]
        np.testing.assert_allclose(sub.worst_reversal_bp, sub[f'regret{h}_bp'], atol=1e-8, rtol=0)
        np.testing.assert_allclose(sub.runner_gap_bp, sub[f'gap{h}_bp'], atol=1e-8, rtol=0)
    dates = primary.merge(continuous, on=['panel', 'date', 'horizon'], validate='one_to_one')
    assert len(dates) == len(continuous)
    np.testing.assert_allclose(dates.worst_reversal_bp, 100 * dates.best_delete, atol=1e-8, rtol=0)
    np.testing.assert_allclose(dates.runner_gap_bp, dates.baseline_gap_bp, atol=1e-8, rtol=0)
    assert (dates.bound_violations == 0).all()
    return dict(matched_original_horizon_origins=len(merged), matched_original_continuous_origins=len(dates),
                max_weight_zero_error_percentage_points=float(dates.roundtrip_maximum.max()))


def main():
    read = lambda name: pd.read_csv(REVIEW / f'{name}.csv')
    filtered_intervals(read('filtered_origins')).to_csv(REVIEW / 'filtered_inference.csv', index=False)
    chronology_intervals(read('shuffles')).to_csv(REVIEW / 'chronology_inference.csv', index=False)
    if (RESULTS / 'decisions.csv.gz').is_file() and (RESULTS / 'fx_decisions.csv.gz').is_file():
        checked = crosscheck(read('paired_origins'), read('continuous_origins'))
        (REVIEW / 'crosschecks.json').write_text(json.dumps(checked, indent=2) + '\n')
        print(json.dumps(checked))


if __name__ == '__main__':
    main()
