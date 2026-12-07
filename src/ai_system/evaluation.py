import sqlite3
from contextlib import closing
from io import BytesIO
from time import perf_counter

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .training import infer


def save_model(path, scope, name, record):
    payload = BytesIO()
    torch.save(record, payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS models (scope TEXT, name TEXT, payload BLOB, PRIMARY KEY(scope, name))")
        db.execute("INSERT INTO models VALUES (?, ?, ?)", (scope, name, payload.getvalue()))


def saved_models(path, scope):
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT name, payload FROM models WHERE scope = ? ORDER BY name", (scope,))
        return {f"Saved MLP: {name}": torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
                for name, payload in rows}


def baselines(data, split):
    train, _, test = (part.numpy() for part in split.ids)
    x, y = data.values[:, :-1].astype(float), data.values[:, -1].astype(float)
    estimators = {
        "Linear regression": LinearRegression(),
        "KNN": KNeighborsRegressor(n_neighbors=min(5, len(train))),
        "Decision tree": DecisionTreeRegressor(random_state=split.seed),
        "Random forest": RandomForestRegressor(n_estimators=100, random_state=split.seed, n_jobs=1),
    }
    models = {}
    for name, estimator in estimators.items():
        model = make_pipeline(StandardScaler(), estimator)
        started = perf_counter()
        model.fit(x[train], y[train])
        seconds = perf_counter() - started
        models[name] = model, model.predict(x[test]), seconds
    return models


def compare(test, networks, classic):
    truth = test[:, -1].astype(float)
    spread = np.sum((truth - truth.mean()) ** 2)
    outputs = {name: (values, seconds) for name, (_, values, seconds) in classic.items()}
    outputs.update({name: (infer(record, test[:, :-1]).astype(float), record["seconds"])
                    for name, record in networks.items()})
    scores = []
    for name, (values, seconds) in outputs.items():
        error = values - truth
        r2 = 1 - np.sum(error ** 2) / spread if spread else None
        scores.append((name, r2, np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error)), seconds))
    return sorted(scores, key=lambda row: row[3]), outputs


def predict_sample(values, networks, classic):
    sample = np.asarray([values], dtype=float)
    if not np.isfinite(sample).all() or np.abs(sample).max() > np.finfo(np.float32).max:
        raise ValueError("Enter a finite number for every feature.")
    outputs = {name: model.predict(sample)[0] for name, (model, _, _) in classic.items()}
    outputs.update({name: infer(record, sample)[0] for name, record in networks.items()})
    return [(name, float(value) if np.isfinite(value) else None) for name, value in outputs.items()]
