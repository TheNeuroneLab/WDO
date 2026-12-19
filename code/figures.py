"""Generate the manuscript's vector figures from the recorded results."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from study import RESULTS, ROOT, expected_shortfall, portfolio_returns, read_panel, scan, scenario_losses

FIGURES = ROOT / 'figures'
BLUE = '#195686'
RED = '#a13f2e'
GREY = '#5c646d'
INK = '#242a31'


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#d7dde3', linewidth=.6)
    ax.set_axisbelow(True)


def write(fig, name):
    fig.savefig(FIGURES / f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def draw_budgets(decisions):
    us = decisions[(decisions.panel == 'US industries') & (decisions.spec == 'main')]
    rates = us.groupby(['horizon', 'budget'])[['reversal', 'reversal_5bp']].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True, layout='constrained')
    for ax, metric, title in zip(axes, ('reversal', 'reversal_5bp'), ('Any reversal', 'Reversal of at least 5 bp')):
        for h, color, marker in ((1, BLUE, 'o'), (10, RED, 's')):
            rate = rates.loc[h, metric]
            ax.plot(rate.index, rate, color=color, marker=marker, linewidth=1.7,
                    markersize=4.5, label=f'{h}-day losses')
        budget_marks = [1, 10, 21, 42, 63]
        ax.set_xticks(budget_marks, [str(b) for b in budget_marks])
        ax.axvline(21, color='#919aa3', linewidth=.8, linestyle=':')
        ax.set_title(title, fontsize=11, loc='left')
        ax.set_xlabel('Maximum episode length (sessions)')
        ax.set_ylim(0, 75)
        style(ax)
    axes[0].set_ylabel('Decision windows (%)')
    axes[0].legend(loc='lower right', frameon=False)
    write(fig, 'reversal_by_budget')


def draw_episode():
    frame = read_panel('US industries').loc[:'2020-03-31'].iloc[-756:]
    losses = scenario_losses(portfolio_returns(frame, .20), 10)
    base = expected_shortfall(losses, .025)
    b = 15
    exact, frozen = scan(losses, 10, .025, [b], with_frozen=True)
    n = len(frame) - b + 1
    i, j = frame.columns.get_loc('Utils'), frame.columns.get_loc('Hlth')
    spread = 100 * (exact[0, :n, i] - exact[0, :n, j])
    frozen_spread = 100 * (frozen[0, :n, i] - frozen[0, :n, j])
    best_start = int(spread.argmin())
    fig, ax = plt.subplots(figsize=(7.0, 3.25), layout='constrained')
    ax.axhline(0, color=INK, linewidth=.9)
    ax.axhline(100 * (base[i] - base[j]), color=GREY, linestyle=':', linewidth=1.3, label='Full history')
    ax.plot(frame.index[:n], frozen_spread, '--', color=RED, alpha=.9, linewidth=1.2, label='Frozen thresholds')
    ax.plot(frame.index[:n], spread, color=BLUE, linewidth=1.7, label='Recomputed thresholds')
    ax.scatter(frame.index[best_start], spread[best_start], zorder=4, color=BLUE, s=25)
    ax.annotate('25 Feb 2020', xy=(frame.index[best_start], spread[best_start]),
                xytext=(-10, -5), textcoords='offset points', ha='right', va='top', color=INK)
    ax.set_ylim(min(spread.min(), frozen_spread.min()) - 25, None)
    ax.set_xlim(frame.index[0], frame.index[-1] + pd.Timedelta(days=21))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.set_xlabel('Start date of the common 15-session deletion')
    ax.set_ylabel('Utilities ES minus health ES (bp)')
    ax.legend(loc='lower left', frameon=False)
    style(ax)
    write(fig, 'march_2020_episode')


def draw_chronology(chronology, simulation):
    panels = ['US industries', 'Europe', 'Japan', 'Asia Pacific ex Japan', 'North America', 'ECB FX']
    averages = chronology.groupby('panel')[['observed_bp', 'null_mean_bp']].mean().loc[panels]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 3.5), layout='constrained',
                                      gridspec_kw={'width_ratios': [1.32, 1]})
    for y, row in enumerate(averages.itertuples()):
        left.plot([row.null_mean_bp, row.observed_bp], [y, y], color='#a8b1bb', linewidth=1.45)
        left.plot(row.null_mean_bp, y, marker='o', fillstyle='none', color=BLUE, linestyle='none',
                  label='Shuffled history' if y == 0 else None)
        left.plot(row.observed_bp, y, marker='s', color=RED, linestyle='none',
                  label='Observed history' if y == 0 else None)
    left.set_yticks(range(len(panels)), panels)
    left.set_ylim(len(panels) - .2, -.8)
    left.set_xlim(0, 1.36)
    left.set_xlabel('Mean worst reversal (bp)')
    left.legend(loc='lower right', frameon=False, fontsize=8)
    left.set_title('Empirical panels, fixed 21 sessions', loc='left', fontsize=11)
    style(left)

    simulation = simulation.assign(gap=simulation.observed_regret_bp - simulation.shuffle_regret_bp)
    stats = simulation.groupby('rho').gap.agg(['mean', 'std', 'size'])
    ci = 1.96 * stats['std'] / np.sqrt(stats['size'])
    right.axhline(0, color=GREY, linestyle=':', linewidth=1)
    right.errorbar(stats.index, stats['mean'], yerr=ci, color=BLUE, marker='o',
                   linewidth=1.5, markersize=5, capsize=3)
    right.set_xticks(stats.index, [f'{rho:g}' for rho in stats.index])
    right.set_xlabel('State persistence')
    right.set_ylabel('Observed minus shuffled (bp)')
    right.set_title('Simulation, up to 21 sessions', loc='left', fontsize=11)
    style(right)
    write(fig, 'chronology')


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42})
    draw_budgets(pd.read_csv(RESULTS / 'decisions.csv.gz', low_memory=False))
    draw_episode()
    chronology = pd.concat([pd.read_csv(RESULTS / name)
                            for name in ('chronology.csv', 'fx_chronology.csv')], ignore_index=True)
    draw_chronology(chronology, pd.read_csv(RESULTS / 'simulation.csv'))


if __name__ == '__main__':
    main()
