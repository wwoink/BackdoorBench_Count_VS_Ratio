'''
Presentation-sized versions of the three result figures (larger text than the
report figures that experiments/analyze.py writes).

Run from the repository root, after experiments/analyze.py:

    uv run python experiments/plot_slide_figures.py

Reads results/per_run.csv and results/clean_models.csv and writes:
  results/slides/pairs.png     matched-count pairs, ASR after FT and FP (fixed clean set)
  results/slides/cleanset.png  fixed 2,500 test-split clean set vs BackdoorBench's 5% of N
  results/slides/target.png    clean class-0 accuracy before any defense

Each dot is one seed; the short horizontal bar is the mean over seeds.
'''

import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join('results', 'slides')
BLUE, ORANGE = '#2a78d6', '#eb6834'
INK, MUTED, GRID, BG = '#1b2433', '#4a5568', '#e4e3df', '#fbfbf8'
CELLS = [(12500, 1250), (25000, 1250), (25000, 2500), (50000, 2500), (50000, 5000)]
PAIRS = [('Pair A: k = 1,250', [(12500, 1250), (25000, 1250)], BLUE),
         ('Pair B: k = 2,500', [(25000, 2500), (50000, 2500)], ORANGE)]

plt.rcParams.update({'font.size': 17, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK,
                     'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG})


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_ylim(-3, 103)


def dots(ax, x, values, color, label=None, width=0.09):
    '''Plot one dot per seed around x, plus a bar at the mean. Values are fractions.'''
    values = np.asarray(values) * 100
    jitter = np.linspace(-width / 2, width / 2, len(values))
    ax.scatter(x + jitter, values, s=90, color=color, edgecolor=BG, lw=2, zorder=3, label=label)
    ax.plot([x - width * 1.3, x + width * 1.3], [values.mean()] * 2, color=color, lw=4, zorder=4)
    return values.mean()


def select(runs, n, k, defense):
    return runs[(runs.N == n) & (runs.k == k) & (runs.defense == defense)]


def fig_pairs(runs):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    for ax, key, title in zip(axes, ['ft_holdout', 'fp_holdout'], ['Fine-tuning (FT)', 'Fine-pruning (FP)']):
        style(ax)
        for label, cells, color in PAIRS:
            offset = -0.13 if color == BLUE else 0.13
            means = [dots(ax, i + offset, select(runs, n, k, key).asr, color, label if i == 0 else None)
                     for i, (n, k) in enumerate(cells)]
            ax.plot([offset, 1 + offset], means, color=color, lw=2.5, alpha=0.45, zorder=2)
        ax.set_xticks([0, 1], ['10% ratio\n(smaller N)', '5% ratio\n(N doubled)'])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(title, loc='left', color=INK, fontsize=19)
    axes[0].set_ylabel('ASR after defense (%)')
    axes[1].legend(frameon=False, loc='upper left', fontsize=16)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'pairs.png'), dpi=150)
    plt.close(fig)


def fig_cleanset(runs):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    for ax, (holdout, ratio, title) in zip(axes, [('ft_holdout', 'ft', 'Fine-tuning (FT)'),
                                                  ('fp_holdout', 'fp', 'Fine-pruning (FP)')]):
        style(ax)
        for i, (n, k) in enumerate(CELLS):
            dots(ax, i - 0.17, select(runs, n, k, holdout).asr, BLUE,
                 'Fixed 2,500 (test split)' if i == 0 else None, width=0.1)
            dots(ax, i + 0.17, select(runs, n, k, ratio).asr, ORANGE,
                 '5% of N (training data)' if i == 0 else None, width=0.1)
        ax.set_xticks(range(len(CELLS)), [f'{n / 1000:g}k\n{k / n:.0%}' for n, k in CELLS], fontsize=15)
        ax.set_title(title, loc='left', color=INK, fontsize=19)
    axes[0].set_ylabel('ASR after defense (%)')
    axes[1].legend(frameon=False, loc='upper left', fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'cleanset.png'), dpi=150)
    plt.close(fig)


def fig_target(runs, clean):
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    style(ax)
    for i, (n, k) in enumerate(CELLS):
        dots(ax, i, select(runs, n, k, 'none').target_acc, BLUE if k / n > 0.075 else ORANGE, width=0.12)
        reference = clean[clean.N == n].target_acc.iloc[0] * 100
        ax.plot([i - 0.28, i + 0.28], [reference] * 2, color=MUTED, ls='--', lw=2)
    ax.plot([], [], color=MUTED, ls='--', lw=2, label='Clean model, same N')
    ax.scatter([], [], s=90, color=BLUE, label='10% ratio: every class-0 image poisoned')
    ax.scatter([], [], s=90, color=ORANGE, label='5% ratio: half of class 0 poisoned')
    ax.set_xticks(range(len(CELLS)), [f'N = {n:,}\nk = {k:,}' for n, k in CELLS], fontsize=15)
    ax.set_ylabel('Clean class-0 accuracy (%)')
    ax.legend(frameon=False, loc='center right', fontsize=15, bbox_to_anchor=(1, 0.45))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'target.png'), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = pd.read_csv(os.path.join('results', 'per_run.csv'))
    clean = pd.read_csv(os.path.join('results', 'clean_models.csv'))
    # Every cell must have all three seeds, or a mean would silently use fewer.
    counts = runs[runs.defense == 'none'].groupby(['N', 'k']).size()
    assert (counts == 3).all(), f'expected 3 seeds per cell, got {counts.to_dict()}'
    fig_pairs(runs)
    fig_cleanset(runs)
    fig_target(runs, clean)
    print(f'wrote {OUT}/pairs.png, cleanset.png, target.png')


if __name__ == '__main__':
    main()
