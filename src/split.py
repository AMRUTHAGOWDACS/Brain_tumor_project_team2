import random
from collections import defaultdict
from typing import List, Tuple

from sklearn.model_selection import StratifiedGroupKFold


def stratified_group_split(labels: List[str], groups: List[str], seed: int) -> Tuple[List[int], List[int]]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(X=labels, y=labels, groups=groups):
        return list(train_idx), list(test_idx)
    raise RuntimeError("Failed to create stratified group split")


def stratified_group_split_three(
    labels: List[str],
    groups: List[str],
    seed: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[List[int], List[int], List[int]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be between 0 and 0.5")
    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 0.0:
        raise ValueError("train_ratio + val_ratio must be less than 1.0")

    # Estimate maximum safe folds based on per-class group counts.
    group_label = {}
    for lbl, grp in zip(labels, groups):
        if grp not in group_label:
            group_label[grp] = lbl
    class_groups = defaultdict(int)
    for lbl in group_label.values():
        class_groups[lbl] += 1
    min_groups = min(class_groups.values()) if class_groups else 1
    n_splits = min(20, min_groups)
    if n_splits < 4:
        n_splits = max(2, min_groups)

    train_folds = max(1, round(train_ratio * n_splits))
    val_folds = max(1, round(val_ratio * n_splits))
    if train_folds + val_folds >= n_splits:
        val_folds = max(1, n_splits - train_folds - 1)
    test_folds = n_splits - train_folds - val_folds
    if test_folds < 1:
        test_folds = 1
        if train_folds + val_folds + test_folds > n_splits:
            val_folds = max(1, n_splits - train_folds - test_folds)

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_for_index = [-1] * len(labels)
    for fold, (_, test_idx) in enumerate(splitter.split(X=labels, y=labels, groups=groups)):
        for i in test_idx:
            fold_for_index[i] = fold

    folds = list(range(n_splits))
    random.Random(seed).shuffle(folds)
    train_set = set(folds[:train_folds])
    val_set = set(folds[train_folds:train_folds + val_folds])
    test_set = set(folds[train_folds + val_folds:])

    train_idx = [i for i, f in enumerate(fold_for_index) if f in train_set]
    val_idx = [i for i, f in enumerate(fold_for_index) if f in val_set]
    test_idx = [i for i, f in enumerate(fold_for_index) if f in test_set]
    return train_idx, val_idx, test_idx
