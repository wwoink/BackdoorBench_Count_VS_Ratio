'''
Analyze the count-vs-ratio experiments after experiments/run_experiments.py finishes.

Run from the repository root:

    uv run python experiments/analyze.py            # tables + model evaluation + plots
    uv run python experiments/analyze.py --no-eval  # tables + plots from the saved CSVs only

Outputs go to results/:
  per_run.csv          one row per (model, defense): clean accuracy, ASR, and, with
                       evaluation on, target-class accuracy and the defense clean-set loss
  by_cell.csv          mean and standard deviation over seeds for every cell and defense
  matched_pairs.csv    ASR after each defense for the two matched-count pairs
  clean_models.csv     clean accuracy of the three clean models
  fig_matched_pairs.png, fig_clean_set.png, fig_target_class.png

Metric definitions:
  acc            accuracy on the 7,500-image evaluation split
  asr            attack success rate on the poisoned evaluation images (non-target classes)
  target_acc     accuracy on the clean evaluation images of the target class (class 0)
  clean_set_loss mean cross-entropy of the model, before the defense runs, on the exact
                 clean images that defense fine-tuned on (no augmentation). Lower means
                 the model already fits those images, so fine-tuning has less to learn.
'''

import argparse
import glob
import os
import re
import sys

sys.path = ['./'] + sys.path

import numpy as np
import pandas as pd

RECORD = 'record'
OUT = 'results'
TARGET = 0
# (defense key, label, summary csv inside record/<run>/)
DEFENSES = [
    ('none', 'No defense', 'attack_df_summary.csv'),
    ('ft_holdout', 'FT, fixed 2,500 set', 'defense/ft_holdout/ft_df_summary.csv'),
    ('ft', 'FT, 5% of N', 'defense/ft/ft_df_summary.csv'),
    ('fp_holdout', 'FP, fixed 2,500 set', 'defense/fp_holdout/finetune_df_summary.csv'),
    ('fp', 'FP, 5% of N', 'defense/fp/finetune_df_summary.csv'),
]
PAIRS = {'A (k=1,250)': [(12500, 1250), (25000, 1250)],
         'B (k=2,500)': [(25000, 2500), (50000, 2500)]}
# Reference categorical palette, slots 1-3 (validated for all-pairs use).
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def last_row(path):
    df = pd.read_csv(path, index_col=0)
    return df.loc['last'].astype(float)


def collect():
    rows = []
    for run in sorted(glob.glob(os.path.join(RECORD, 'sig_N*_k*_s*'))):
        m = re.fullmatch(r'sig_N(\d+)_k(\d+)_s(\d+)', os.path.basename(run))
        if not m:
            continue  # skips smoke_ runs
        n, k, seed = map(int, m.groups())
        for key, label, rel in DEFENSES:
            path = os.path.join(run, rel)
            if not os.path.exists(path):
                print(f'missing {path}')
                continue
            r = last_row(path)
            rows.append({'run': os.path.basename(run), 'N': n, 'k': k, 'ratio': k / n,
                         'target_class_poisoned': k / (n / 10), 'seed': seed,
                         'defense': key, 'acc': r['test_acc'], 'asr': r['test_asr']})
    return pd.DataFrame(rows)


def clean_models():
    rows = []
    for run in sorted(glob.glob(os.path.join(RECORD, 'clean_N*_s*'))):
        n, seed = map(int, re.fullmatch(r'clean_N(\d+)_s(\d+)', os.path.basename(run)).groups())
        df = pd.read_csv(os.path.join(run, 'attack_df.csv'))
        rows.append({'run': os.path.basename(run), 'N': n, 'seed': seed, 'acc': df['test_acc'].iloc[-1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model evaluation

def evaluate(per_run, clean):
    '''Add target-class accuracy and the defense clean-set loss by reloading every model.'''
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR10
    from utils.aggregate_block.dataset_and_transform_generate import get_transform
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    from utils.count_vs_ratio import nested_balanced_subset, test_split

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tf = get_transform('cifar10', 32, 32, train=False)
    root = './data/cifar10'
    test = CIFAR10(root, train=False, download=False, transform=tf)
    train = CIFAR10(root, train=True, download=False, transform=tf)
    holdout_idx, eval_idx = test_split(test.targets)
    eval_target = Subset(test, [i for i in eval_idx if test.targets[i] == TARGET])
    holdout = Subset(test, holdout_idx)

    def model_from(state):
        net = generate_cls_model('preactresnet18', num_classes=10, image_size=32)
        # Fine-pruning saves pruned layers as weight_orig * weight_mask; fold them back.
        for key in [k for k in state if k.endswith('_orig')]:
            base = key[:-len('_orig')]
            state[base] = state.pop(key) * state.pop(base + '_mask')
        net.load_state_dict(state)
        return net.to(device).eval()

    @torch.no_grad()
    def run(net, ds):
        '''Return (accuracy, mean cross-entropy) of net on ds.'''
        correct, loss, total = 0, 0.0, 0
        for x, y in DataLoader(ds, batch_size=500, shuffle=False, num_workers=0):
            x, y = x.to(device), y.to(device)
            out = net(x)
            correct += (out.argmax(1) == y).sum().item()
            loss += F.cross_entropy(out, y, reduction='sum').item()
            total += len(y)
        return correct / total, loss / total

    load = lambda p: torch.load(p, map_location='cpu', weights_only=False)['model']
    target_acc, clean_loss = [], []
    for run_name, group in per_run.groupby('run', sort=False):
        print(f'evaluating {run_name}')
        n, seed = group['N'].iloc[0], group['seed'].iloc[0]
        attacked = model_from(load(os.path.join(RECORD, run_name, 'attack_result.pt')))
        subset = nested_balanced_subset(train.targets, n, seed)
        for _, row in group.iterrows():
            key = row['defense']
            if key == 'none':
                net = attacked
            else:
                net = model_from(load(os.path.join(RECORD, run_name, 'defense', key, 'defense_result.pt')))
            target_acc.append((row.name, run(net, eval_target)[0]))
            if key == 'none':
                clean_loss.append((row.name, np.nan))
                continue
            if key.endswith('holdout'):
                clean_set = holdout
            else:
                # index.txt holds positions inside the training subset that the defense used
                log = 'log/index.txt' if key == 'ft' else 'index.txt'
                pos = np.loadtxt(os.path.join(RECORD, run_name, 'defense', key, log), dtype=int)
                clean_set = Subset(train, subset[pos])
            # Loss of the model before defense: how well it already fits this clean set.
            clean_loss.append((row.name, run(attacked, clean_set)[1]))
    per_run = per_run.copy()
    per_run['target_acc'] = pd.Series(dict(target_acc))
    per_run['clean_set_loss'] = pd.Series(dict(clean_loss))

    clean = clean.copy()
    clean['target_acc'] = [run(model_from(torch.load(os.path.join(RECORD, r, 'clean_model.pth'),
                                                     map_location='cpu')), eval_target)[0]
                           for r in clean['run']]
    return per_run, clean


# ---------------------------------------------------------------- tables

def summarize(per_run):
    metrics = [c for c in ['acc', 'asr', 'target_acc', 'clean_set_loss'] if c in per_run]
    g = per_run.groupby(['N', 'k', 'ratio', 'defense'])[metrics]
    out = g.mean().add_suffix('_mean').join(g.std().add_suffix('_std')).join(g.size().rename('seeds'))
    order = {key: i for i, (key, _, _) in enumerate(DEFENSES)}
    out = out.reset_index().sort_values(['N', 'k', 'defense'], key=lambda s: s.map(order) if s.name == 'defense' else s)
    return out


def matched_pairs(per_run):
    rows = []
    for pair, cells in PAIRS.items():
        for n, k in cells:
            sub = per_run[(per_run.N == n) & (per_run.k == k)]
            for key, label, _ in DEFENSES:
                vals = sub[sub.defense == key]['asr']
                rows.append({'pair': pair, 'N': n, 'k': k, 'ratio': k / n, 'defense': label,
                             'asr_mean': vals.mean(), 'asr_std': vals.std(),
                             'asr_per_seed': ' / '.join(f'{v:.3f}' for v in vals)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots

def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def dots_with_mean(ax, x, vals, color, label=None, width=0.08):
    '''Per-seed dots plus a short mean bar, so the seed spread stays visible.'''
    vals = np.asarray(vals) * 100
    jitter = np.linspace(-width / 2, width / 2, len(vals)) if len(vals) > 1 else [0]
    ax.scatter(x + np.asarray(jitter), vals, s=36, color=color, edgecolor='white', linewidth=1.5,
               zorder=3, label=label)
    ax.plot([x - width, x + width], [vals.mean()] * 2, color=color, linewidth=2.5, zorder=4)


def fig_matched_pairs(per_run, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, key, title in zip(axes, ['ft_holdout', 'fp_holdout'], ['Fine-tuning', 'Fine-pruning']):
        style(ax)
        for (pair, cells), color, off in zip(PAIRS.items(), [BLUE, ORANGE], [-0.12, 0.12]):
            means = []
            for xi, (n, k) in enumerate(cells):
                vals = per_run[(per_run.N == n) & (per_run.k == k) & (per_run.defense == key)]['asr']
                dots_with_mean(ax, xi + off, vals, color, label=f'Pair {pair}' if xi == 0 else None)
                means.append(vals.mean() * 100)
            ax.plot([off, 1 + off], means, color=color, linewidth=2, alpha=0.5, zorder=2)
        ax.set_xticks([0, 1], ['10% ratio\n(smaller N)', '5% ratio\n(N doubled)'])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-3, 103)
        ax.set_title(f'{title}, fixed 2,500-image clean set', fontsize=10, color=INK, loc='left')
    axes[0].set_ylabel('ASR after defense (%)', color=INK, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('Same poison count, different ratio: ASR follows the ratio', fontsize=11, color=INK,
                 x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_clean_set(per_run, path):
    import matplotlib.pyplot as plt
    cells = sorted(per_run[['N', 'k']].drop_duplicates().itertuples(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (hold, ratio_key, title) in zip(axes, [('ft_holdout', 'ft', 'Fine-tuning'),
                                                   ('fp_holdout', 'fp', 'Fine-pruning')]):
        style(ax)
        for xi, (n, k) in enumerate(cells):
            sel = (per_run.N == n) & (per_run.k == k)
            dots_with_mean(ax, xi - 0.15, per_run[sel & (per_run.defense == hold)]['asr'], BLUE,
                           label='Fixed 2,500 set (test split)' if xi == 0 else None)
            dots_with_mean(ax, xi + 0.15, per_run[sel & (per_run.defense == ratio_key)]['asr'], ORANGE,
                           label='5% of N (training data)' if xi == 0 else None)
        ax.set_xticks(range(len(cells)),
                      [f'N={n // 1000 if n % 1000 == 0 else n / 1000}k\nk={k:,}\n{k / n:.0%}' for n, k in cells],
                      fontsize=8)
        ax.set_ylim(-3, 103)
        ax.set_title(title, fontsize=10, color=INK, loc='left')
    axes[0].set_ylabel('ASR after defense (%)', color=INK, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('Clean-set source: same size at N=50k, different outcome', fontsize=11, color=INK,
                 x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_target_class(per_run, clean, path):
    import matplotlib.pyplot as plt
    cells = sorted(per_run[['N', 'k']].drop_duplicates().itertuples(index=False))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    style(ax)
    for xi, (n, k) in enumerate(cells):
        vals = per_run[(per_run.N == n) & (per_run.k == k) & (per_run.defense == 'none')]['target_acc']
        dots_with_mean(ax, xi, vals, BLUE if k / n > 0.075 else ORANGE)
        ref = clean[clean.N == n]['target_acc']
        if len(ref):
            ax.plot([xi - 0.2, xi + 0.2], [ref.iloc[0] * 100] * 2, color=MUTED, linestyle='--', linewidth=1.2)
    ax.plot([], [], color=MUTED, linestyle='--', label='Clean model, same N')
    ax.scatter([], [], color=BLUE, label='10% ratio: whole target class poisoned')
    ax.scatter([], [], color=ORANGE, label='5% ratio: half the target class poisoned')
    ax.set_xticks(range(len(cells)), [f'N={n:,}\nk={k:,}' for n, k in cells], fontsize=8)
    ax.set_ylim(-3, 103)
    ax.set_ylabel('Clean target-class accuracy (%)', color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.set_title('Before defense: clean images of class 0', fontsize=10, color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--no-eval', action='store_true', help='skip reloading the models')
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    per_run, clean = collect(), clean_models()
    if not args.no_eval:
        per_run, clean = evaluate(per_run, clean)
    per_run.to_csv(os.path.join(OUT, 'per_run.csv'), index=False)
    clean.to_csv(os.path.join(OUT, 'clean_models.csv'), index=False)
    summarize(per_run).to_csv(os.path.join(OUT, 'by_cell.csv'), index=False)
    matched_pairs(per_run).to_csv(os.path.join(OUT, 'matched_pairs.csv'), index=False)

    fig_matched_pairs(per_run, os.path.join(OUT, 'fig_matched_pairs.png'))
    fig_clean_set(per_run, os.path.join(OUT, 'fig_clean_set.png'))
    if 'target_acc' in per_run:
        fig_target_class(per_run, clean, os.path.join(OUT, 'fig_target_class.png'))
    print(f'wrote {OUT}/')


if __name__ == '__main__':
    main()
