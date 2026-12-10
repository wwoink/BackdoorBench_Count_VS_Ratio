# Ratio or Count? BackdoorBench's low-ratio defense paradox

CIS 6930 (Generative AI, USF, Fall 2026) course project, built on
[BackdoorBench](https://github.com/SCLBD/BackdoorBench) @ `f02e353`.
The original BackdoorBench README is kept in [README_BackdoorBench.md](README_BackdoorBench.md).

BackdoorBench reports that on CIFAR-10, fine-tuning removes the SIG backdoor at a 10% poisoning
ratio but fails at 5%. With all 50,000 training images, the ratio and the number of poisoned
images change together. This project trains on nested, class-balanced subsets of 12,500, 25,000
and 50,000 images, so two matched pairs keep the poison count fixed while the ratio halves.

Headline result (fine-tuning with a fixed 2,500-image held-out clean set, mean of 3 seeds):

| Pair | 10% ratio | 5% ratio (same count) |
| --- | --- | --- |
| A, k = 1,250 | 2.4% ASR | 43.5% ASR |
| B, k = 2,500 | 4.3% ASR | 48.5% ASR |

The ratio, not the count, decides whether the defense works. Full results are in `results/`
and in the report.

## Install

Requires an NVIDIA GPU with a driver that supports CUDA 12.8, and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

`uv.lock` pins every package (Python 3.11, PyTorch 2.7.1 + CUDA 12.8). `requirements.txt` is the
same pinned list for pip users. CIFAR-10 downloads automatically to `data/cifar10` on first use.

## Smoke test (about 3 minutes on an RTX 4080)

```
uv run python experiments/run_experiments.py --smoke
```

Trains one poisoned model (N = 12,500, k = 1,250, seed 0) for 1 epoch, then runs fine-tuning and
fine-pruning for 1 epoch each. The numbers are meaningless; it checks that the pipeline runs end
to end. Delete `record/smoke_*` to run it again.

## Reproduce the results

```
uv run python experiments/run_experiments.py
uv run python experiments/analyze.py
```

The first command runs all 78 steps (15 poisoned models, 3 clean models, 60 defense runs; about
18 GPU-hours on an RTX 4080). Finished steps are skipped, so it can be restarted. The second
command writes `results/per_run.csv`, `by_cell.csv`, `matched_pairs.csv`, `clean_models.csv` and
the three report figures. The headline table above is in `results/matched_pairs.csv`.

Seeds: `--seeds` (default 0 1 2) sets the training subset, the poisoned images and the training
randomness. The test split uses its own fixed seed (2026). Every run is logged to
`record/runs.jsonl` with its command, seed, git commit, GPU, time and exit code.

## Where things are

| Path | What it does |
| --- | --- |
| `utils/count_vs_ratio.py` | Nested class-balanced subsets; fixed 2,500 / 7,500 test split |
| `experiments/run_experiments.py` | Runs every attack, clean model and defense |
| `experiments/analyze.py` | Tables, target-class accuracy, clean-set loss, figures |
| `defense/ft.py`, `defense/fp.py` | `--clean_source test_holdout` (fixed set) or `train_ratio` (5% of N) |
| `config/` | BackdoorBench's hyperparameters, unchanged |

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for what was changed relative to BackdoorBench.

## License

BackdoorBench is licensed CC BY-NC 4.0; this fork is for noncommercial academic use.
