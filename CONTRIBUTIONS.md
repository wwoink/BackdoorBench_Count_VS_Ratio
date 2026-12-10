# Contributions

Base repository: [SCLBD/BackdoorBench](https://github.com/SCLBD/BackdoorBench) @ commit `f02e353`.
Everything not listed below is BackdoorBench's code, unmodified.

| Component | Origin | What I changed |
| --- | --- | --- |
| SIG attack (`attack/sig.py`, `utils/bd_img_transform/sig.py`) | BackdoorBench @ f02e353 | Unmodified; the poison count is set with the existing `--p_num` option |
| PreAct-ResNet18 and training loop (`attack/prototype.py`, `attack/badnet.py`) | BackdoorBench @ f02e353 | Added `--train_size`, `--subset_seed` and `--use_test_split` |
| Nested subsets and test split (`utils/count_vs_ratio.py`) | Mine | Class-balanced nested training subsets; fixed 2,500 / 7,500 split of the test set |
| Dataset construction (`utils/aggregate_block/dataset_and_transform_generate.py`) | BackdoorBench @ f02e353 | Applies the subset and the evaluation split; new `defense_clean_dataset_generate` for the 2,500-image defense set |
| Attack loading (`utils/save_load_attack.py`) | BackdoorBench @ f02e353 | Rebuilds the same subset and split when a defense loads a model; exposes the defense clean set |
| Fine-tuning and fine-pruning (`defense/ft.py`, `defense/fp.py`) | BackdoorBench @ f02e353 | Added `--clean_source {train_ratio, test_holdout}`; FP now subsets the clean data with the indices it logs (upstream drew them twice) |
| Dataset wrapper (`utils/bd_dataset_v2.py`) | BackdoorBench @ f02e353 | Guard against infinite recursion when Windows data-loader workers unpickle the wrapper |
| Experiment runner (`experiments/run_experiments.py`) | Mine | Runs all 78 steps and the smoke test; logs command, seed, git commit, GPU, time and exit code to `record/runs.jsonl` |
| Analysis (`experiments/analyze.py`) | Mine | Summary tables, target-class accuracy, clean-set loss, report figures |
| Slide figures (`experiments/plot_slide_figures.py`, `experiments/plot_trigger_examples.py`) | Mine | Presentation versions of the result figures; SIG trigger examples |
| Environment (`pyproject.toml`, `uv.lock`, `requirements.txt`) | Mine | Pinned environment for PyTorch 2.7.1 + CUDA 12.8 |
