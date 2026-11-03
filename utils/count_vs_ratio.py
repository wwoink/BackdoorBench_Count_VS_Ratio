'''
Data splits for the count-vs-ratio experiments (not part of upstream BackdoorBench).

Two things are defined here:

1. Nested, class-balanced training subsets. For a given subset seed, each class's
   training indices are shuffled once; a subset of size N takes the first N/10
   indices of every class. Because every size takes a prefix of the same shuffled
   order, the 12,500 subset is contained in the 25,000 subset, which is contained
   in the 50,000 subset. Size is therefore the only thing that changes.

2. A fixed split of the test set into a defense clean set (250 per class, 2,500
   total) and an evaluation set (750 per class, 7,500 total). The split uses its
   own fixed seed, so it is identical for every cell and every training seed.
   Defenses only ever see the clean set; metrics are only computed on the
   evaluation set.
'''

from typing import List, Sequence

import numpy as np

NUM_CLASSES = 10
DEFENSE_CLEAN_PER_CLASS = 250
TEST_SPLIT_SEED = 2026


def _indices_by_class(labels: Sequence[int], num_classes: int) -> List[np.ndarray]:
    labels = np.asarray(labels)
    return [np.where(labels == c)[0] for c in range(num_classes)]


def nested_balanced_subset(labels: Sequence[int], train_size: int, subset_seed: int,
                           num_classes: int = NUM_CLASSES) -> np.ndarray:
    '''Indices of a class-balanced subset of size train_size, nested across sizes.'''
    if train_size % num_classes != 0:
        raise ValueError(f"train_size={train_size} must be divisible by {num_classes}")
    per_class = train_size // num_classes
    rng = np.random.default_rng(subset_seed)
    chosen = []
    for class_idx in _indices_by_class(labels, num_classes):
        if per_class > len(class_idx):
            raise ValueError(f"asked for {per_class} images per class, only {len(class_idx)} exist")
        # The permutation depends only on the seed and the class, never on train_size,
        # which is what makes smaller subsets prefixes of larger ones.
        chosen.append(rng.permutation(class_idx)[:per_class])
    return np.sort(np.concatenate(chosen))


def test_split(labels: Sequence[int], num_classes: int = NUM_CLASSES,
               clean_per_class: int = DEFENSE_CLEAN_PER_CLASS,
               seed: int = TEST_SPLIT_SEED):
    '''Return (defense_clean_indices, evaluation_indices) into the test set.'''
    rng = np.random.default_rng(seed)
    clean, evaluation = [], []
    for class_idx in _indices_by_class(labels, num_classes):
        shuffled = rng.permutation(class_idx)
        clean.append(shuffled[:clean_per_class])
        evaluation.append(shuffled[clean_per_class:])
    return np.sort(np.concatenate(clean)), np.sort(np.concatenate(evaluation))
