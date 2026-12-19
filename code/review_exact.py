"""Exact continuous weights, practical threshold bounds, and timing harness."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from review_common import (ALPHA, BUDGET, PANELS_ALL, REVIEW, SEED, WINDOW,
                           random_generator)
from study import ROOT, SUFFIX, TOL, anchors, build, expected_shortfall, portfolio_returns, read_panel, scan, scenario_losses

NATIVE = REVIEW / f'review_exact{SUFFIX}'
API = None
SUMMARY = ('episodes', 'portfolio_scores', 'pairs', 'breakpoints',
           'strict_exact', 'strict_delete', 'strict_grid', 'material_exact', 'material_delete',
           'material_grid', 'bound_positive', 'error_positive', 'error_sum', 'rank_bound_sum',
           'exact_bound_sum', 'fraction_exact_bound_sum', 'fraction_rank_bound_sum', 'maximum_error',
           'signs_certified', 'episodes_certified', 'all_positive_episode_certificates',
           'bound_violations', 'roundtrip_maximum', 'best_exact', 'best_delete', 'best_grid',
           'material_interior_only', 'material_off_grid_only', 'strict_interior_only', 'strict_off_grid_only',
           'directional_bound_sum', 'directional_signs_certified', 'directional_episodes_certified',
           'directional_all_positive_certificates', 'directional_ratio_sum')
BENCHMARK = ((252, 5, 12), (756, 5, 12), (756, 21, 12), (756, 63, 12),
             (756, 21, 2), (756, 21, 6), (756, 21, 24), (1512, 21, 6),
             (3024, 5, 12), (3024, 21, 6))


def runtime_library():
    global API
    if API is None:
        API = ctypes.CDLL(str(NATIVE))
        ptr, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        API.continuous_audit.argtypes = [ptr, i, i, i, i, f, i, ptr, ptr]
        API.continuous_audit.restype = None
        API.continuous_summary_size.restype = i
        API.direct_scan.argtypes = [ptr, i, i, i, i, f, ptr, i]
        API.direct_scan.restype = None
        assert API.continuous_summary_size() == len(SUMMARY)
    return API


def compile_native():
    mode = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
    compiler = os.environ.get('CXX', 'c++')
    subprocess.run([compiler, '-O3', '-std=c++17', *mode, str(ROOT / 'code' / 'review_exact.cpp'),
                    '-o', str(NATIVE)], check=True)
    return subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]


def exact_audit(losses, horizon, budget, alpha):
    losses = np.ascontiguousarray(losses, dtype=np.float64)
    days = len(losses) + horizon - 1
    winner = int(expected_shortfall(losses, alpha).argmin())
    exact, _ = scan(losses, horizon, alpha, np.arange(1, budget + 1))
    out = np.empty(len(SUMMARY))
    runtime_library().continuous_audit(losses.ctypes.data, days, horizon, losses.shape[1], budget,
                                       alpha, winner, exact.ctypes.data, out.ctypes.data)
    result = dict(zip(SUMMARY, out))
    if result['bound_violations'] or result['roundtrip_maximum'] > 1e-10:
        raise AssertionError(result)
    return result


def direct_enumeration(losses, h, budget, alpha):
    """Independently sort and evaluate every weight from each rank prefix."""
    sorting = np.argsort(-losses, axis=0, kind='stable')
    ordered = np.take_along_axis(losses, sorting, axis=0)
    n = len(losses)
    days = n + h - 1
    winner = expected_shortfall(losses, alpha).argmin()
    best = 0.
    interior_episodes = 0
    counts = np.arange(1, n + 1)[:, None]
    for b in range(1, budget + 1):
        for start in range(days - b + 1):
            affected = (sorting >= max(0, start - h + 1)) & (sorting < min(n, start + b))
            d = affected[:, 0].sum()
            a_count = np.cumsum(affected, axis=0)
            denom = a_count - alpha * d
            numer = alpha * (n - d) - (counts - a_count)
            eta = np.divide(numer, denom, out=np.zeros_like(numer), where=denom != 0)
            grid = np.r_[0., 1., eta[(eta > 0) & (eta < 1)]]
            local = []
            for weight in grid:
                weights = np.where(affected, weight, 1.)
                cum = np.cumsum(weights, axis=0)
                required = alpha * (n - d + weight * d)
                used = np.minimum(weights, np.maximum(0., required - cum + weights))
                es = (used * ordered).sum(axis=0) / required
                local.append(es[winner] - es.min())
            best = max(best, max(local))
            interior_episodes += max(local) > TOL and local[0] <= TOL
    return best, interior_episodes


def verify_audit():
    demo = np.array([(15., 19.), (2., 17.), (1., 3.), (19., 16.)])
    result = exact_audit(demo, 1, 1, .40)
    np.testing.assert_allclose([result['best_exact'], result['best_delete']], [.5, 0.], atol=1e-10)
    rng = random_generator(29)
    for i in range(64):
        h = int(rng.integers(1, 6))
        n = int(rng.integers(23, 49))
        budget = int(rng.integers(1, 7))
        alpha = float(rng.choice([.025, .04, .125, .40, .80]))
        losses = rng.normal(size=(n, 3))
        if i % 2:
            losses = losses.round(1)
        native = exact_audit(losses, h, budget, alpha)
        exact, only = direct_enumeration(losses, h, budget, alpha)
        np.testing.assert_allclose(native['best_exact'], exact, atol=1e-10)
        assert native['strict_interior_only'] == only, (native, only)
    return 65


def empirical_batch(task):
    p, ends = task
    panel = PANELS_ALL[p]
    frame = read_panel(panel)
    daily = portfolio_returns(frame, .20)
    rows = []
    for h in (1, 10):
        paths = scenario_losses(daily, h)
        for end in ends:
            losses = paths[end + 1 - WINDOW:end + 2 - h]
            baseline = np.sort(expected_shortfall(losses, ALPHA))
            r = exact_audit(losses, h, BUDGET, ALPHA)
            rows.append(dict(panel=panel, date=str(frame.index[end].date()), horizon=h,
                             baseline_gap_bp=100 * (baseline[1] - baseline[0]), **r))
    return rows


def aggregate_weights(rows):
    for (panel, h), sample in rows.groupby(['panel', 'horizon']):
        s = sample.select_dtypes('number').sum()
        positive = max(1, s.error_positive)
        summary = {'panel': panel, 'horizon': h, 'origins': len(sample),
                   'certified_stable_origins': int((sample.all_positive_episode_certificates == sample.episodes).sum()),
                   'exact_stable_origins': int((sample.best_delete <= TOL).sum()),
                   'directional_stable_origins': int((sample.directional_all_positive_certificates == sample.episodes).sum()),
                   'episodes': int(s.episodes), 'candidates_scored': int(s.portfolio_scores),
                   'breakpoints': int(s.breakpoints), 'pair_signs_certified_rate': s.signs_certified / s.pairs,
                   'all_signs_certified_rate': s.episodes_certified / s.episodes,
                   'directional_sign_rate': s.directional_signs_certified / s.pairs,
                   'directional_episode_rate': s.directional_episodes_certified / s.episodes,
                   'mean_directional_bound_bp': 100 * s.directional_bound_sum / s.portfolio_scores,
                   'nonzero_errors': int(s.error_positive), 'mean_error_bp': 100 * s.error_sum / s.portfolio_scores,
                   'mean_error_if_positive_bp': 100 * s.error_sum / positive,
                   'mean_rank_bound_bp': 100 * s.rank_bound_sum / s.portfolio_scores,
                   'mean_ratio_to_exact_bound': s.fraction_exact_bound_sum / positive,
                   'mean_ratio_to_rank_bound': s.fraction_rank_bound_sum / positive,
                   'mean_ratio_to_directional_bound': s.directional_ratio_sum / positive,
                   'maximum_error_bp': 100 * sample.maximum_error.max(),
                   'maximum_endpoint_error_pp': sample.roundtrip_maximum.max()}
        for name, threshold in [('strict', TOL), ('material', .05 - TOL)]:
            if name == 'strict':
                eligible = sample
                has = lambda a: a > threshold
            else:
                eligible = sample[sample.baseline_gap_bp >= 5 - 100 * TOL]
                has = lambda a: a >= threshold
            summary[f'{name}_origins_eligible'] = len(eligible)
            for method in ('exact', 'delete', 'grid'):
                summary[f'{name}_origins_{method}'] = int(has(eligible['best_' + method]).sum())
                summary[f'{name}_episodes_{method}'] = int(s[f'{name}_{method}'])
            summary[f'{name}_episodes_interior_only'] = int(s[f'{name}_interior_only'])
            summary[f'{name}_episodes_off_grid_only'] = int(s[f'{name}_off_grid_only'])
        yield summary


def make_benchmark(days, budget, candidates):
    rng = random_generator(30, days, budget, candidates)
    daily = rng.normal(size=(days, candidates)) + rng.standard_normal((days, 1))
    return np.ascontiguousarray(scenario_losses(daily, 10))


def timed_kernel(method, dims):
    days, budget, candidates = dims
    losses = make_benchmark(*dims)
    if method == 'fenwick':
        return scan(losses, 10, ALPHA, np.arange(1, budget + 1))[0]
    out = np.empty((budget, days, candidates))
    runtime_library().direct_scan(losses.ctypes.data, days, 10, candidates, budget, ALPHA,
                                  out.ctypes.data, int(method == 'selection'))
    return out


def benchmark_child(method, dims):
    elapsed = []
    checksum = None
    for _ in range(3):
        start = time.perf_counter()
        values = timed_kernel(method, dims)
        elapsed.append(time.perf_counter() - start)
        checksum = float(np.sum(values[:, 0]))
        del values
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = peak if sys.platform == 'darwin' else peak * 1024
    print(json.dumps(dict(method=method, wall_seconds=float(np.median(elapsed)), repetitions=elapsed,
                          rss_mib=rss_bytes / 2**20, checksum=checksum)))


def run_benchmarks():
    results = []
    for dims in BENCHMARK:
        days, budget, candidates = dims
        valid = np.arange(days) + np.arange(1, budget + 1)[:, None] <= days
        fenwick = timed_kernel('fenwick', dims)[valid]
        for method in ('fenwick', 'selection', 'sort'):
            exact = fenwick if method == 'fenwick' else timed_kernel(method, dims)[valid]
            error = float(np.max(np.abs(exact - fenwick)))
            if error > 1e-10:
                raise AssertionError((dims, method, error))
            child = subprocess.check_output([sys.executable, __file__, '--kernel', method,
                                              '--shape', *map(str, dims)], text=True)
            result = json.loads(child)
            del result['checksum']
            results.append(dict(days=days, budget=budget, candidates=candidates, horizon=10,
                                episodes=int(valid.sum()), output_mib=budget * days * candidates * 8 / 2**20,
                                maximum_error_pp=error, **result))
        print(f'Benchmark complete for {days} days, budget {budget}, {candidates} candidates', flush=True)
    pd.DataFrame(results).to_csv(REVIEW / 'computational_benchmark.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--only', choices=('theory', 'benchmark'))
    parser.add_argument('--kernel', choices=('fenwick', 'selection', 'sort'))
    parser.add_argument('--shape', type=int, nargs=3)
    args = parser.parse_args()
    if args.kernel:
        benchmark_child(args.kernel, args.shape)
        return
    REVIEW.mkdir(exist_ok=True)
    build()
    compiler = compile_native()
    start = time.perf_counter()
    if args.only != 'benchmark':
        validated = verify_audit()
        tasks = []
        for p, panel in enumerate(PANELS_ALL):
            end_dates = read_panel(panel).index
            ends = [i for i in anchors(end_dates, WINDOW, 'Y') if end_dates[i].month == 12]
            tasks.extend((p, ends[i:i + 4]) for i in range(0, len(ends), 4))
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, batch in enumerate(pool.map(empirical_batch, tasks), 1):
                rows.extend(batch)
                if i % 10 == 0 or i == len(tasks):
                    print(f'Exact-weight batches {i}/{len(tasks)}', flush=True)
        result = pd.DataFrame(rows)
        result.to_csv(REVIEW / 'continuous_origins.csv', index=False)
        pd.DataFrame(aggregate_weights(result)).to_csv(REVIEW / 'continuous_summary.csv', index=False)
        (REVIEW / 'continuous_run.json').write_text(json.dumps(dict(
            workers=args.workers, seed=SEED, validation_cases=validated, seconds=time.perf_counter() - start,
            compiler=compiler, platform=platform.platform(), checked_origins=len(result)), indent=2) + '\n')
    if args.only != 'theory':
        started = time.perf_counter()
        run_benchmarks()
        (REVIEW / 'benchmark_run.json').write_text(json.dumps(dict(
            workers=1, seed=SEED, compiler=compiler, platform=platform.platform(),
            processor=platform.processor(), repeats_per_kernel=3,
            seconds=time.perf_counter() - started), indent=2) + '\n')


if __name__ == '__main__':
    main()
