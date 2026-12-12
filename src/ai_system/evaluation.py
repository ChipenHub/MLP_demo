from time import perf_counter

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score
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


def evaluation_metrics(truth, predictions, classes=()):
    if classes:
        labels = predictions.argmax(axis=1)
        return {"Accuracy": float(accuracy_score(truth, labels)),
                "Macro F1": float(f1_score(truth, labels, labels=range(len(classes)), average="macro", zero_division=0))}
    truth = truth.astype(float)
    error = predictions.astype(float) - truth
    spread = np.sum((truth - truth.mean()) ** 2)
    squared = error ** 2
    return {"R²": float(1 - squared.sum() / spread) if spread else None,
            "RMSE": float(np.sqrt(squared.mean())), "MAE": float(np.abs(error).mean())}


def regression_diagnostics(test, predictions, column_names, feature_index):
    residuals = predictions.astype(float) - test[:, -1].astype(float)
    absolute = np.abs(residuals)
    if residuals.min() == residuals.max():
        histogram = [[float(residuals[0]), float(residuals[0]), len(residuals)]]
    else:
        counts, edges = np.histogram(residuals, bins=min(15, max(1, int(np.sqrt(len(residuals))))))
        histogram = [[float(lo), float(hi), int(count)] for lo, hi, count in zip(edges, edges[1:], counts)]
    column = test[:, feature_index].astype(float)
    cuts = np.unique(np.quantile(column, [0.25, 0.5, 0.75]))
    cuts = cuts[cuts < column.max()]
    groups = np.searchsorted(cuts, column, side="left")
    segments = []
    for index in range(len(cuts) + 1):
        matching = groups == index
        if matching.any():
            segments.append([float(column[matching].min()), float(column[matching].max()), int(matching.sum()),
                             float(absolute[matching].mean()), float(residuals[matching].mean())])
    return dict(bias=float(residuals.mean()), quantiles=np.quantile(absolute, [0.5, 0.9, 0.95]).tolist(),
                histogram=histogram,
                feature=column_names[feature_index], segments=segments)


def cv_summary(folds):
    if not folds:
        return None
    summary = []
    for name in folds[0]["scores"]:
        values = [fold["scores"][name] for fold in folds if fold["scores"][name] is not None]
        summary.append([name, float(np.mean(values)) if values else None,
                        float(np.std(values)) if values else None, len(values)])
    return dict(summary=summary, folds=folds)


def compare(test, runs, references):
    truth = test[:, -1]
    outputs = {name: (values, seconds) for name, (_, values, seconds) in references.items()}
    outputs.update({name: (predict_run(record, test[:, :-1]).astype(float), record["seconds"])
                    for name, record in runs.items()})
    scores = []
    for name, (values, seconds) in outputs.items():
        metrics = evaluation_metrics(truth, values)
        scores.append((name, metrics["R²"], metrics["RMSE"], metrics["MAE"], seconds))
    return sorted(scores, key=lambda row: row[3]), outputs


def predict_sample(values, runs, references):
    sample = np.asarray([values], dtype=float)
    outputs = {name: model.predict(sample)[0] for name, (model, _, _) in references.items()}
    outputs.update({name: predict_run(record, sample)[0] for name, record in runs.items()})
    return [(name, float(value) if np.isfinite(value) else None) for name, value in outputs.items()]
