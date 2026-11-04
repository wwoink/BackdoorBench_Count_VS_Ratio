'''
Run the count-vs-ratio experiments: five SIG cells x 3 seeds, one clean model per
training-set size, and fine-tuning / fine-pruning on every poisoned model with both
clean-set sources.

Run from the repository root:

    uv run python experiments/run_experiments.py            # full experiment
    uv run python experiments/run_experiments.py --smoke     # tiny end-to-end check
    uv run python experiments/run_experiments.py --dry-run   # print commands only

Every step writes its outputs to record/<run name>/, its console log to
record/logs/<run name>/<step>.log, and one line to record/runs.jsonl with the
command, seed, git commit, GPU, timing and exit code.
Finished steps are skipped, so an interrupted run can be restarted with the same
command.
'''

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

import torch

# (training-set size N, poisoned images k). Ratio = k / N.
CELLS = [
    (12500, 1250),   # 10%  Pair A
    (25000, 1250),   # 5%   Pair A
    (25000, 2500),   # 10%  Pair B
    (50000, 2500),   # 5%   Pair B, reproduction
    (50000, 5000),   # 10%  reproduction
]
SEEDS = [0, 1, 2]
CLEAN_SIZES = [12500, 25000, 50000]
CLEAN_SEED = 0

DEFENSES = ['ft', 'fp']
# test_holdout: fixed 2,500-image clean set (main setting)
# train_ratio:  BackdoorBench's 5% of the training subset (clean-set ablation)
CLEAN_SOURCES = ['test_holdout', 'train_ratio']

RECORD = 'record'
MANIFEST = os.path.join(RECORD, 'runs.jsonl')


def git_state():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'],
                                         text=True).strip())
    return commit, dirty


def attack_cmd(name, n, k, seed, epochs):
    cmd = [sys.executable, 'attack/sig.py',
           '--yaml_path', './config/attack/prototype/cifar10.yaml',
           '--bd_yaml_path', './config/attack/sig/default.yaml',
           '--train_size', str(n), '--subset_seed', str(seed), '--p_num', str(k),
           '--random_seed', str(seed), '--use_test_split', '--num_workers', '0',
           '--save_folder_name', name]
    return cmd + (['--epochs', str(epochs)] if epochs else [])


def clean_cmd(name, n, seed, epochs):
    cmd = [sys.executable, 'attack/prototype.py',
           '--yaml_path', './config/attack/prototype/cifar10.yaml',
           '--train_size', str(n), '--subset_seed', str(seed),
           '--random_seed', str(seed), '--use_test_split', '--num_workers', '0',
           '--save_folder_name', name]
    return cmd + (['--epochs', str(epochs)] if epochs else [])


def defense_cmd(name, defense, clean_source, seed, epochs, smoke=False):
    cmd = [sys.executable, f'defense/{defense}.py',
           '--result_file', name,
           '--yaml_path', f'./config/defense/{defense}/cifar10.yaml',
           '--dataset', 'cifar10', '--num_workers', '0',
           '--clean_source', clean_source, '--random_seed', str(seed)]
    if smoke and defense == 'fp':
        # Fine-pruning re-evaluates after every pruning step; prune 10% per step
        # instead of 1% so the smoke test stays under 10 minutes.
        cmd += ['--once_prune_ratio', '0.1']
    return cmd + (['--epochs', str(epochs)] if epochs else [])


def defense_dir(name, defense, clean_source):
    folder = f'{defense}_holdout' if clean_source == 'test_holdout' else defense
    return os.path.join(RECORD, name, 'defense', folder)


def build_jobs(args):
    '''Return (run name, step, command, done-marker file, metadata) in execution order.'''
    jobs = []
    cells = CELLS[:1] if args.smoke else CELLS
    seeds = [0] if args.smoke else args.seeds
    prefix = 'smoke_' if args.smoke else ''
    sources = CLEAN_SOURCES[:1] if args.smoke else CLEAN_SOURCES

    for n, k in cells:
        for seed in seeds:
            name = f'{prefix}sig_N{n}_k{k}_s{seed}'
            meta = {'kind': 'sig', 'N': n, 'k': k, 'ratio': k / n, 'seed': seed}
            jobs.append((name, 'attack', attack_cmd(name, n, k, seed, args.epochs),
                         os.path.join(RECORD, name, 'attack_result.pt'), meta))
            for defense in DEFENSES:
                for source in sources:
                    jobs.append((name, f'{defense}_{source}',
                                 defense_cmd(name, defense, source, seed, args.defense_epochs, args.smoke),
                                 os.path.join(defense_dir(name, defense, source), 'defense_result.pt'),
                                 {**meta, 'defense': defense, 'clean_source': source}))

    if not args.smoke and not args.skip_clean:
        for n in CLEAN_SIZES:
            name = f'clean_N{n}_s{CLEAN_SEED}'
            jobs.append((name, 'clean', clean_cmd(name, n, CLEAN_SEED, args.epochs),
                         os.path.join(RECORD, name, 'clean_model.pth'),
                         {'kind': 'clean', 'N': n, 'k': 0, 'ratio': 0.0, 'seed': CLEAN_SEED}))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--smoke', action='store_true',
                        help='one cell, one seed, 1 epoch, fixed clean set only; under 10 minutes')
    parser.add_argument('--dry-run', action='store_true', help='print the commands without running them')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--skip-clean', action='store_true', help='do not train the clean models')
    parser.add_argument('--epochs', type=int, default=None,
                        help='training epochs (default: the yaml value, 100)')
    parser.add_argument('--defense-epochs', type=int, default=None,
                        help='defense epochs (default: the yaml value)')
    args = parser.parse_args()
    if args.smoke:
        args.epochs = args.epochs or 1
        args.defense_epochs = args.defense_epochs or 1

    os.makedirs(RECORD, exist_ok=True)
    commit, dirty = git_state()
    if dirty and not (args.smoke or args.dry_run):
        print('WARNING: tracked files have uncommitted changes; results will not map to a commit.')
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'

    jobs = build_jobs(args)
    todo = [j for j in jobs if not os.path.exists(j[3])]
    print(f'{len(jobs)} steps, {len(jobs) - len(todo)} already done, {len(todo)} to run')

    failed_models = set()
    for i, (name, step, cmd, marker, meta) in enumerate(todo, 1):
        print(f'[{i}/{len(todo)}] {name} {step}')
        if name in failed_models:
            print('    skipped: training this model failed')
            continue
        if args.dry_run:
            print('   ', ' '.join(cmd))
            continue
        model_dir = os.path.join(RECORD, name)
        if step in ('attack', 'clean') and os.path.isdir(model_dir):
            # A training step that was interrupted leaves record/<name>/ without its
            # result file; the attack scripts refuse an existing folder, so clear it.
            print(f'    removing unfinished {model_dir}')
            shutil.rmtree(model_dir)
        # Logs live outside record/<name>/: the attack scripts refuse an existing folder.
        log_dir = os.path.join(RECORD, 'logs', name)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f'{step}.log')
        start = time.time()
        with open(log_path, 'w') as log:
            code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        entry = {'name': name, 'step': step, **meta, 'command': cmd,
                 'git_commit': commit, 'git_dirty': dirty, 'gpu': gpu,
                 'started': datetime.datetime.fromtimestamp(start).isoformat(timespec='seconds'),
                 'minutes': round((time.time() - start) / 60, 2), 'exit_code': code,
                 'log': log_path}
        with open(MANIFEST, 'a') as f:
            f.write(json.dumps(entry) + '\n')
        if code != 0:
            print(f'    FAILED (exit {code}); see {log_path}')
            if step in ('attack', 'clean'):
                failed_models.add(name)  # its defenses cannot run
        else:
            print(f'    done in {entry["minutes"]} min')


if __name__ == '__main__':
    main()
