from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

ALGORITHMS = {
    "mlp": ("MLP", ()),
    "knn": ("KNN", (("neighbors", "Neighbors", 5, 1, 100),)),
    "tree": ("Decision tree", (("depth", "Maximum depth", 8, 1, 64),)),
    "forest": ("Random forest", (("trees", "Trees", 100, 1, 500), ("depth", "Maximum depth", 16, 1, 64))),
    "boosting": ("Histogram gradient boosting", (("iterations", "Iterations", 100, 1, 500),
                                                 ("leaves", "Maximum leaf nodes", 31, 2, 128))),
}


def make_estimator(algorithm, params, seed, train_count):
    if algorithm == "knn":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=min(params["neighbors"], train_count),
                                                                     algorithm="brute", n_jobs=1))
    if algorithm == "tree":
        return DecisionTreeRegressor(max_depth=params["depth"], random_state=seed)
    if algorithm == "forest":
        return RandomForestRegressor(n_estimators=params["trees"], max_depth=params["depth"], random_state=seed, n_jobs=1)
    if algorithm == "boosting":
        return HistGradientBoostingRegressor(max_iter=params["iterations"], max_leaf_nodes=params["leaves"],
                                             random_state=seed, early_stopping=False)
    raise ValueError("Select an algorithm.")


def fit_classical(data, config, *, split=None, evaluate_test=True):
    split = config.split(data) if split is None else split
    train, validation, test = (part.numpy() for part in split.ids)
    x, y = data.values[:, :-1].astype(float), data.values[:, -1].astype(float)
    model = make_estimator(config.algorithm, config.params, config.seed, len(train))
    started = perf_counter()
    with threadpool_limits(limits=1):
        model.fit(x[train], y[train])
        seconds = perf_counter() - started
        def mae(ids):
            prediction = model.predict(x[ids])
            if not np.isfinite(prediction).all():
                raise ValueError("Predictions are not finite.")
            return float(np.abs(y[ids] - prediction).mean())

        return dict(model=model, seconds=seconds, mae=mae(test) if evaluate_test else None,
                    validation_mae=mae(validation) if len(validation) else None)
PYTHON_IMPORTS = '''\
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from time import perf_counter'''
PYTHON_SECTIONS = (make_estimator, fit_classical)
