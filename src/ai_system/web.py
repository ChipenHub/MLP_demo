import math
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from secrets import token_hex
from threading import Lock

import numpy as np
import torch
from flask import Flask, abort, request, session
from waitress import serve
from werkzeug.exceptions import HTTPException

from .data import DEMO_FILE, Dataset, Source
from .evaluation import baselines, compare, predict_sample, save_model, saved_models
from .training import Split, fit

MB = 1024 ** 2
CURRENT = "Current MLP"


class TrainingRun:
    def __init__(self, pool, data, split, widths, epochs, rate):
        self.epochs = epochs
        self.rate = rate
        self.history = []
        self.lock = Lock()
        self.future = pool.submit(fit, data, split, widths, epochs, rate, self.record_epoch)

    def record_epoch(self, row):
        with self.lock:
            self.history.append(row)

    @property
    def running(self):
        return not self.future.done()

    def result(self):
        if self.running or self.future.exception() is not None:
            return None
        return self.future.result()

    def view(self):
        running = self.running
        result = self.result() if not running else None
        error = None
        if not running and result is None:
            exc = self.future.exception()
            error = str(exc) if isinstance(exc, ValueError) else "Training failed."
        with self.lock:
            history = list(self.history)
        return dict(epochs=self.epochs, rate=self.rate, history=history, running=running,
                    error=error, best=result["state"]["epoch"] if result else None,
                    mae=result["mae"] if result else None)


@dataclass
class Workspace:
    source: Source | None = None
    data: Dataset | None = None
    split: Split | None = None
    hidden: list[int] | None = None
    run: TrainingRun | None = None
    classic: dict | None = None
    evaluation: tuple | None = None
    lock: Lock = field(default_factory=Lock)

    @property
    def unlocked(self):
        if self.run and self.run.result():
            return 4
        if self.hidden is not None:
            return 3
        if self.split is not None:
            return 2
        return 1 if self.data is not None else 0

    def view(self):
        return dict(unlocked=self.unlocked, source=source_view(self.source),
                    selection=selection_view(self.data), split=split_view(self.split),
                    hidden=self.hidden, run=self.run.view() if self.run else None)

    def replace_source(self, source):
        self.source = source
        self.data = None
        self.set_split(None)

    def set_data(self, data):
        if self.data is None or self.data.signature != data.signature:
            self.set_split(None)
        self.data = data

    def set_split(self, split):
        self.split = split
        self.hidden = self.run = self.classic = self.evaluation = None

    def set_hidden(self, hidden):
        if hidden != self.hidden:
            self.hidden = hidden
            self.run = self.evaluation = None


def source_view(source):
    if source is None:
        return None
    table = source.table
    target = "price_wan" if "price_wan" in table.columns else table.columns[-1]
    preview = table.head(8).replace([np.inf, -np.inf], np.nan)
    preview = preview.astype(object).where(preview.notna(), None)
    return dict(name=source.name, columns=table.columns.tolist(), rows=len(table),
                target=target, preview=preview.values.tolist())


def selection_view(data):
    if data is None:
        return None
    return dict(target=data.target, features=data.features, rows=len(data.rows), dropped=data.dropped)


def split_view(split):
    if split is None:
        return None
    return dict(train=split.train_pct, validation=split.val_pct, seed=split.seed, counts=split.counts)


def json_body():
    body = request.get_json()
    if not isinstance(body, dict):
        abort(400, "Invalid request.")
    return body


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer from {low} to {high}.")
    return value


def data_action(workspace):
    if workspace.source is None:
        raise ValueError("Upload a CSV file first.")
    body = json_body()
    target, features = body.get("target"), body.get("features")
    if not isinstance(target, str) or not isinstance(features, list) or not all(isinstance(f, str) for f in features):
        raise ValueError("Select a target and input columns.")
    data = Dataset.select(workspace.source, target, features)
    summary = selection_view(data)
    if not body.get("confirm") and not body.get("preset"):
        return {"selection": summary}
    if not data.features or len(data.rows) < 3:
        return dict(error="Select input columns with at least three valid rows.", selection=summary), 400
    if data.dropped and body.get("drop") is not True:
        return dict(error="Confirm removal of invalid rows.", selection=summary), 400
    if body.get("preset"):
        split = Split.create(len(data.rows), 70, 15, 42)
        workspace.set_data(data)
        if not workspace.split or split_view(split) != split_view(workspace.split):
            workspace.set_split(split)
        workspace.set_hidden([32, 16])
    else:
        workspace.set_data(data)
    return workspace.view()


def evaluation_data(workspace, database):
    data, split = workspace.data, workspace.split
    if workspace.classic is None:
        workspace.classic = baselines(data, split)
    if workspace.evaluation is None:
        saved = saved_models(database, data.scope(split))
        networks = {CURRENT: workspace.run.result(), **saved}
        test = data.values[split.ids[2].numpy()]
        scores, outputs = compare(test, networks, workspace.classic)
        workspace.evaluation = networks, scores, outputs
    return workspace.evaluation


def evaluation_view(workspace, database):
    data, split = workspace.data, workspace.split
    networks, scores, outputs = evaluation_data(workspace, database)
    model = request.args.get("model", CURRENT)
    if model not in outputs:
        model = CURRENT
    train, _, test = (part.numpy() for part in split.ids)
    actual = data.values[test, -1]
    predicted = outputs[model][0]
    count = len(test)
    samples = np.linspace(0, count - 1, min(count, 600), dtype=int)
    plot = [[float(actual[i]), float(predicted[i])] for i in samples]
    pages = (count + 24) // 25
    page = min(pages, max(1, request.args.get("page", 1, type=int)))
    start, stop = (page - 1) * 25, min(page * 25, count)
    rows = [[int(data.rows[test[i]]), float(actual[i]), float(predicted[i])] for i in range(start, stop)]
    configs = {name: record["config"] for name, record in networks.items()}
    return dict(scores=scores, models=list(outputs), model=model, configs=configs,
                plot=plot, rows=rows, page=page, pages=pages,
                defaults=np.median(data.values[train, :-1].astype(float), axis=0).tolist())


def create_app(database=Path("runs/experiments.sqlite3")):
    app = Flask(__name__, static_url_path="/assets")
    app.config.update(SECRET_KEY=token_hex(32), SESSION_COOKIE_SAMESITE="Strict",
                      TRUSTED_HOSTS=["127.0.0.1", "localhost"], MAX_CONTENT_LENGTH=16 * MB + 65536)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-training")
    app.extensions["training_pool"] = pool
    browsers = {}
    browsers_lock = Lock()
    demo = Source.read(DEMO_FILE.name, DEMO_FILE.read_bytes())

    @app.errorhandler(HTTPException)
    def http_error(error):
        return {"error": error.description}, error.code

    @app.errorhandler(ValueError)
    def value_error(error):
        return {"error": str(error)}, 400

    @app.after_request
    def response_headers(response):
        response.headers["Content-Security-Policy"] = "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/<mode>", defaults={"action": "state"})
    @app.route("/api/<mode>/<action>", methods=["GET", "POST"])
    def workspace_api(mode, action):
        if mode not in ("demo", "csv"):
            abort(404)
        if request.method == "POST" and request.headers.get("X-Workbench") != "1":
            abort(403)
        if "browser" not in session:
            session["browser"] = token_hex(16)
        with browsers_lock:
            browser = browsers.setdefault(session["browser"], {})
            workspace = browser.get(mode)
            if workspace is None:
                workspace = browser[mode] = Workspace(source=demo if mode == "demo" else None)
        with workspace.lock:
            if request.method == "GET":
                if action == "state":
                    return workspace.view()
                if action == "train" and workspace.run:
                    return workspace.run.view()
                if action == "evaluation" and workspace.unlocked == 4:
                    return evaluation_view(workspace, database)
                abort(404)

            if workspace.run and workspace.run.running:
                abort(409, "Training is in progress.")
            if action == "upload" and mode == "csv":
                upload = request.files.get("file")
                if not upload or not upload.filename.lower().endswith(".csv"):
                    raise ValueError("Select a CSV file.")
                blob = upload.stream.read(16 * MB + 1)
                if len(blob) > 16 * MB:
                    abort(413, "Maximum CSV size is 16 MiB.")
                workspace.replace_source(Source.read(upload.filename, blob))
            elif action == "data":
                return data_action(workspace)
            elif action == "split" and workspace.unlocked >= 1:
                body = json_body()
                train = integer(body.get("train"), 1, 98, "Training percentage")
                val = integer(body.get("validation"), 1, 98, "Validation percentage")
                seed = integer(body.get("seed"), 0, 2147483647, "Random seed")
                split = Split.create(len(workspace.data.rows), train, val, seed)
                if not body.get("confirm"):
                    return {"split": split_view(split)}
                if not workspace.split or split_view(split) != split_view(workspace.split):
                    workspace.set_split(split)
            elif action == "network" and workspace.unlocked >= 2:
                hidden = json_body().get("hidden")
                if not isinstance(hidden, list) or not 1 <= len(hidden) <= 8:
                    raise ValueError("Use one to eight hidden layers.")
                workspace.set_hidden([integer(n, 1, 256, "Layer width") for n in hidden])
            elif action == "train" and workspace.unlocked >= 3:
                body = json_body()
                epochs = integer(body.get("epochs"), 1, 1000, "Epochs")
                rate = body.get("rate")
                if type(rate) not in (float, int) or not 0.00001 <= rate <= 0.1:
                    raise ValueError("Learning rate must be from 0.00001 to 0.1.")
                widths = [len(workspace.data.features), *workspace.hidden, 1]
                workspace.evaluation = None
                workspace.run = TrainingRun(pool, workspace.data, workspace.split, widths, epochs, rate)
                return workspace.run.view()
            elif action == "save" and workspace.unlocked == 4:
                name = json_body().get("name")
                if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
                    raise ValueError("Enter a model name from 1 to 80 characters.")
                try:
                    save_model(database, workspace.data.scope(workspace.split), name.strip(), workspace.run.result())
                except sqlite3.IntegrityError:
                    abort(409, "A model with that name already exists for this dataset and split.")
                workspace.evaluation = None
                return {"model": f"Saved MLP: {name.strip()}"}
            elif action == "predict" and workspace.unlocked == 4:
                values = json_body().get("values")
                if (not isinstance(values, list) or len(values) != len(workspace.data.features)
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                    raise ValueError("Enter a finite number for every feature.")
                networks, _, _ = evaluation_data(workspace, database)
                return {"predictions": predict_sample(values, networks, workspace.classic)}
            else:
                abort(404)
            return workspace.view()

    return app


def main():
    torch.set_num_threads(1)
    app = create_app()
    print("http://127.0.0.1:8502", flush=True)
    serve(app, listen="127.0.0.1:8502", max_request_body_size=app.config["MAX_CONTENT_LENGTH"])
