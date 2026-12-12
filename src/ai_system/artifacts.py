from dataclasses import asdict
from functools import lru_cache
from inspect import getsource
from pprint import pformat
from textwrap import dedent

from . import training
from .classical import ALGORITHMS, PYTHON_IMPORTS, PYTHON_SECTIONS
from .data import BUILT_INS, built_in, classified_rows, numeric_rows, read_table
from .experiments import MAX_TRIALS, search_enabled, trial_count
from .training import ACTIVATIONS, RunConfig


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer from {low} to {high}.")
    return value


def number(value, low, high, label):
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError(f"{label} must be a number from {low} to {high}.")
    return float(value)


def optional(form, key, default=0):
    value = form.get(key)
    return default if value is None or value == "" else value


def candidates(form, key, parser, low, high, label):
    values = optional(form, key, [])
    if not isinstance(values, list) or len(values) > MAX_TRIALS:
        raise ValueError(f"{label} must have at most {MAX_TRIALS} entries.")
    return list(dict.fromkeys(parser(value, low, high, label) for value in values))


def parse_config(form):
    algorithm = form.get("algorithm", "mlp")
    if not isinstance(algorithm, str) or algorithm not in ALGORITHMS:
        raise ValueError("Select an algorithm.")
    task = form.get("task","regression")
    if task not in ("regression","classification") or (task=="classification" and algorithm!="mlp"):
        raise ValueError("Classification supports MLP only.")
    train = integer(form.get("train"), 1, 98, "Training percentage")
    validation = integer(form.get("validation"), 1, 98, "Validation percentage")
    if train + validation >= 100:
        raise ValueError("Reserve at least 1% for the test set.")
    seed = integer(form.get("seed"), 0, 2147483647, "Random seed")
    cv_folds = optional(form, "cv_folds")
    if type(cv_folds) is not int or (cv_folds != 0 and not 2 <= cv_folds <= 10):
        raise ValueError("CV folds must be blank or an integer from 2 to 10.")
    if algorithm != "mlp":
        params = form.get("params", {})
        if not isinstance(params, dict) or set(params) - {key for key, *_ in ALGORITHMS[algorithm][1]}:
            raise ValueError("Invalid algorithm parameters.")
        validated = {key: integer(params.get(key, default), low, high, label)
                     for key, label, default, low, high in ALGORITHMS[algorithm][1]}
        return RunConfig(train, validation, seed, [], "", 1, 0.0, algorithm, validated, cv_folds=cv_folds)
    device = form.get("device", "auto")
    if device not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Select a valid training device.")
    activation, rate, hidden = form.get("activation"), form.get("rate"), form.get("hidden")
    if not isinstance(activation, str) or activation not in ACTIVATIONS:
        raise ValueError("Select an activation function.")
    rate = number(rate, 0.00001, 0.1, "Learning rate")
    if not isinstance(hidden, list) or not 1 <= len(hidden) <= 8:
        raise ValueError("Use one to eight hidden layers.")
    config = RunConfig(train, validation, seed, [integer(n, 1, 256, "Layer width") for n in hidden], activation,
                       integer(form.get("epochs"), 1, 1000, "Epochs"), rate, task=task, device=device,
                       dropout=number(optional(form, "dropout"), 0, 0.95, "Dropout"),
                       patience=integer(optional(form, "patience"), 0, 1000, "Early stopping patience"),
                       min_delta=number(optional(form, "min_delta"), 0, 1, "Minimum improvement"),
                       lr_patience=integer(optional(form, "lr_patience"), 0, 1000, "LR plateau patience"),
                       lr_factor=number(optional(form, "lr_factor", 0.5), 0.01, 0.99, "LR reduction factor"),
                       cv_folds=cv_folds,
                       search_seeds=candidates(form, "search_seeds", integer, 0, 2147483647, "Search seeds"),
                       search_rates=candidates(form, "search_rates", number, 0.00001, 0.1, "Search learning rates"),
                       search_dropouts=candidates(form, "search_dropouts", number, 0, 0.95, "Search dropout rates"))
    if trial_count(config) > MAX_TRIALS:
        raise ValueError(f"The search can have at most {MAX_TRIALS} combinations.")
    return config


def fields(form):
    target, features = form.get("target"), form.get("features")
    if (not isinstance(target, str) or not target or not isinstance(features, list) or not features
            or not all(isinstance(col, str) and col for col in features) or target in features
            or len(set(features)) != len(features)):
        raise ValueError("Select a target and distinct input columns.")
    return target, features


def filename(name):
    if not isinstance(name, str):
        raise ValueError("Invalid dataset filename.")
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    if not name.lower().endswith(".csv") or "\x00" in name:
        raise ValueError("Invalid dataset filename.")
    return name


@lru_cache(maxsize=None)
def builtin_digest(key):
    return built_in(key)[0].digest


def configuration(data, config, drop):
    key = next((key for key, (_, name, _) in BUILT_INS.items()
                if data.name == name and data.digest == builtin_digest(key)), None)
    return dict(version=1, dataset=filename(data.name), builtin=key, target=data.target,
                features=data.features, drop=drop, training=asdict(config))


def import_configuration(form):
    version, settings = form.get("version"), form.get("training")
    if type(version) is not int or version != 1 or not isinstance(settings, dict):
        raise ValueError("Unsupported configuration format.")
    target, features = fields(form)
    name = filename(form.get("dataset"))
    key = form.get("builtin")
    if key is not None and (not isinstance(key, str) or key not in BUILT_INS or name != BUILT_INS[key][1]):
        raise ValueError("Invalid built-in dataset reference.")
    if type(form.get("drop")) is not bool:
        raise ValueError("Invalid row cleaning setting.")
    return dict(version=1, dataset=name, builtin=key, target=target, features=features,
                drop=form["drop"], training=asdict(parse_config(settings)))


@lru_cache(maxsize=2)
def python_runtime(mlp):
    numpy_and_csv = """from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd"""
    if mlp:
        learning = getsource(training).split("\ndef infer(", 1)[0].strip()
    else:
        imports = 'from dataclasses import dataclass, field\n\nimport torch\n\nCPU = torch.device("cpu")'
        learning = "\n\n\n".join([PYTHON_IMPORTS, imports, getsource(training.RunConfig).strip(),
                                    getsource(training.Split).strip(),
                                    *(getsource(section).strip() for section in PYTHON_SECTIONS)])
    return "\n\n\n".join((numpy_and_csv, learning, getsource(read_table).strip(), getsource(numeric_rows).strip(), getsource(classified_rows).strip()))


def python_script(config):
    parameters = RunConfig(**config["training"])
    if search_enabled(parameters) or parameters.cv_folds:
        return None
    mlp = config["training"]["algorithm"] == "mlp"
    dependencies = "numpy, pandas, torch" if mlp else "numpy, pandas, torch, scikit-learn"
    header = f"# Requires: {dependencies}\n\n"
    settings = f"CONFIG = {pformat(config, sort_dicts=False)}"
    call = 'fit(data, config, lambda *_: None)' if mlp else 'fit_classical(data, config)'
    metric = '"best_epoch": record["state"]["epoch"]' if mlp else '"validation_mae": record["validation_mae"]'
    entry = dedent(f'''
        def main():
            torch.set_num_threads(1)
            csv = Path(__file__).resolve().with_name(CONFIG["dataset"])
            classification = CONFIG["training"].get("task") == "classification"
            table = read_table(csv.read_bytes(), CONFIG["target"] if classification else None)
            features = CONFIG["features"]
            classes = []
            if classification:
                values, rows, classes = classified_rows(table, CONFIG["target"], features)
            else:
                values, rows = numeric_rows(table, CONFIG["target"], features)
            if len(rows) < len(table) and not CONFIG["drop"]:
                raise ValueError("Invalid rows found; review the CSV or allow dropping them in CONFIG.")
            data = SimpleNamespace(values=values, rows=rows, features=features, classes=classes)
            config = RunConfig(**CONFIG["training"])
            record = {call}
            report = {{{metric}, "test_mae": record["mae"]}}
            if classification:
                state = record["state"]
                model = build_model(state["widths"], state["activation"], dropout=state["dropout"])
                model.load_state_dict(state["weights"])
                test = config.split(data).ids[2]
                scores = predict(model,state,torch.tensor(values[test,:-1]))
                report = dict(classes=classes,best_epoch=state["epoch"],accuracy=float((scores.argmax(1).numpy()==values[test,-1]).mean()))
            if config.algorithm == "mlp":
                report["device"] = record["device"]
            print(json.dumps(report, indent=2))


        if __name__ == "__main__":
            main()
    ''').strip()
    return header + "\n\n\n".join((python_runtime(mlp), settings, entry)) + "\n"
