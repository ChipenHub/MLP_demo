from time import perf_counter

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .training import infer


def baselines(data, split):
    train, _, test = (part.numpy() for part in split.ids)
    x, y = data.values[:, :-1].astype(float), data.values[:, -1].astype(float)
    estimators = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
    }
    models = {}
    for name, model in estimators.items():
        started = perf_counter()
        model.fit(x[train], y[train])
        seconds = perf_counter() - started
        models[name] = model, model.predict(x[test]), seconds
    return models


def predict_run(record, values):
    if "model" in record:
        with threadpool_limits(limits=1):
            return record["model"].predict(values.astype(float))
    return infer(record, values)


def compare(test, runs, references):
    truth = test[:, -1].astype(float)
    spread = np.sum((truth - truth.mean()) ** 2)
    outputs = {name: (values, seconds) for name, (_, values, seconds) in references.items()}
    outputs.update({name: (predict_run(record, test[:, :-1]).astype(float), record["seconds"])
                    for name, record in runs.items()})
    scores = []
    for name, (values, seconds) in outputs.items():
        error = values - truth
        r2 = 1 - np.sum(error ** 2) / spread if spread else None
        scores.append((name, r2, np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error)), seconds))
    return sorted(scores, key=lambda row: row[3]), outputs


def predict_sample(values, runs, references):
    sample = np.asarray([values], dtype=float)
    outputs = {name: model.predict(sample)[0] for name, (model, _, _) in references.items()}
    outputs.update({name: predict_run(record, sample)[0] for name, record in runs.items()})
    return [(name, float(value) if np.isfinite(value) else None) for name, value in outputs.items()]
