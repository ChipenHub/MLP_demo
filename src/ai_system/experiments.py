"""Experiment planning and scheduling, independent of the queue and its storage."""
from dataclasses import dataclass, replace
from itertools import product
from math import prod

import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .evaluation import evaluation_metrics, predict_run
from .training import RunConfig, Split

MAX_TRIALS = 24


def search_enabled(config):
    return bool(config.search_seeds or config.search_rates or config.search_dropouts)


def trial_count(config):
    return prod(max(1, len(values)) for values in (config.search_seeds, config.search_rates, config.search_dropouts))


def trial_configs(config):
    options = product(config.search_seeds or [config.seed], config.search_rates or [config.rate],
                      config.search_dropouts or [config.dropout])
    return [replace(config, fit_seed=seed, rate=rate, dropout=dropout)
            for seed, rate, dropout in options]


def fold_splits(data, config, split):
    if not config.cv_folds:
        return []
    # The original test set is never used as a source of CV rows.
    development = torch.cat(split.ids[:2]).numpy()
    labels = data.values[development, -1].astype(int) if config.task == "classification" else None
    if len(development) < config.cv_folds or (labels is not None and np.bincount(labels).min() < config.cv_folds):
        raise ValueError("Not enough development rows (or rows per class) for the requested CV folds.")
    splitter = StratifiedKFold if labels is not None else KFold
    folds = []
    for pool, holdout in splitter(config.cv_folds, shuffle=True, random_state=config.seed).split(development, labels):
        if config.algorithm == "mlp":
            # Only inner validation can choose an epoch; the fold holdout only scores it.
            pool_labels = labels[pool] if labels is not None else None
            validation_size = max(1, len(pool) * config.validation // (config.train + config.validation))
            if pool_labels is not None:
                validation_size = max(validation_size, len(data.classes))
            try:
                train, validation = train_test_split(pool, test_size=validation_size, stratify=pool_labels,
                                                     random_state=config.seed)
            except ValueError:
                raise ValueError("Each CV training fold needs enough rows for an inner validation split.") from None
            if labels is not None and any(len(np.unique(labels[part])) != len(data.classes)
                                          for part in (train, validation)):
                raise ValueError("Each inner CV partition needs examples of every class. Adjust the data or split.")
        else:
            train, validation = pool, np.array([], dtype=int)
        ids = tuple(torch.from_numpy(development[part]) for part in (train, validation, holdout))
        folds.append(Split(split.train_pct, split.val_pct, split.seed, ids))
    return folds


@dataclass(frozen=True)
class Unit:
    kind: str
    number: int
    config: RunConfig
    split: Split


def schedule(data, config, split, run_unit, winner):
    """Fit candidates, select by validation loss, then score only the winner on CV folds."""
    candidates = trial_configs(config)
    for number, candidate in enumerate(candidates, 1):
        run_unit(Unit("trial", number, candidate, split))
    number, record = winner()
    selected = candidates[number - 1]
    for fold, partition in enumerate(fold_splits(data, config, split), 1):
        run_unit(Unit("fold", fold, selected, partition))
    return record


def heldout_metrics(data, split, record):
    values = data.values[split.ids[2].numpy()]
    predictions = predict_run(record, values[:, :-1])
    if not np.isfinite(predictions).all():
        raise ValueError("Held-out predictions are not finite.")
    return evaluation_metrics(values[:, -1], predictions, data.classes)
