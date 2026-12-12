from collections import OrderedDict
from pathlib import Path
from secrets import token_hex
from threading import Lock

import numpy as np
import torch
from flask import Flask, abort, request, send_from_directory
from waitress import create_server
from werkzeug.exceptions import HTTPException

from .artifacts import configuration, fields, filename, import_configuration, parse_config, python_script
from .classical import ALGORITHMS
from .data import BUILT_INS, DATASET_DIR, Dataset, Source, built_in
from .classification import classifier_evaluation, classifier_predictions
from .evaluation import baselines, compare, cv_summary, predict_sample, regression_diagnostics
from .experiments import fold_splits, search_enabled, trial_count
from .runs import RunManager, load_result
from .training import ACTIVATIONS, available_devices, resolve_device

MB = 1024 ** 2
FLOAT_LIMIT = float(np.finfo(np.float32).max)


def body():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400, "Invalid request.")
    return data


def selection(source, form):
    target, features = fields(form)
    data = Dataset.select(source, target, features, form.get("task","regression"))
    summary = dict(rows=len(data.rows), dropped=data.dropped)
    if data.classes:
        counts = np.bincount(data.values[:,-1].astype(int))
        summary["classes"] = list(zip(data.classes,counts.tolist()))
        summary["invalid_rows"] = np.setdiff1d(np.arange(1,data.total+1),data.rows)[:20].tolist()
    if len(data.rows) < 3:
        return data, summary, "Select input columns with at least three valid rows."
    if data.dropped and form.get("drop") is not True:
        return data, summary, "Confirm removal of invalid rows."
    return data, summary, None


def source_view(source, target):
    table = source.table
    preview = table.head(8).replace([np.inf, -np.inf], np.nan)
    preview = preview.astype(object).where(preview.notna(), None)
    return dict(name=source.name, columns=table.columns.tolist(), rows=len(table),
                target=target, preview=preview.values.tolist())


def evaluation_view(run_id, data, split, runs, classic, names):
    train, _, test = (part.numpy() for part in split.ids)
    actual = data.values[test, -1]
    scores, outputs = compare(data.values[test], runs, classic)
    model = request.args.get("model", run_id)
    if model not in outputs:
        model = run_id
    predicted = outputs[model][0]
    feature = request.args.get("feature", data.features[0])
    feature_index = data.features.index(feature) if feature in data.features else 0
    diagnostics = regression_diagnostics(data.values[test], predicted, data.features, feature_index)
    count = len(test)
    size = 25 if request.args.get("expanded") == "1" else 10
    pages = (count + size - 1) // size
    page = min(pages, max(1, request.args.get("page", 1, type=int))) if size == 25 else 1
    start, stop = (page - 1) * size, min(page * size, count)
    samples = np.linspace(0, count - 1, min(count, 600), dtype=int)
    rows = [[int(data.rows[test[i]]), float(actual[i]), float(predicted[i])] for i in range(start, stop)]
    return dict(scores=[[names.get(key, key), *metrics] for key, *metrics in scores],
                models=[[key, names.get(key, key)] for key in outputs], model=model,
                plot=[[float(actual[i]), float(predicted[i])] for i in samples], rows=rows,
                page=page, pages=pages, count=count, target=data.target, features=data.features, diagnostics=diagnostics,
                defaults=np.median(data.values[train, :-1].astype(float), axis=0).tolist())


def create_app(database=Path("runs/workbench.sqlite3")):
    app = Flask(__name__, static_url_path="/assets")
    app.config.update(TRUSTED_HOSTS=["127.0.0.1", "localhost"], MAX_CONTENT_LENGTH=16 * MB + 65536)
    drafts, classic_cache = OrderedDict(), OrderedDict()
    drafts_lock, classic_lock = Lock(), Lock()

    def manager():
        return app.extensions["run_manager"]

    def draft(form):
        key = form.get("source")
        if not isinstance(key, str):
            abort(400, "Select a dataset first.")
        with drafts_lock:
            if key not in drafts:
                abort(409, "Select the dataset again.")
            drafts.move_to_end(key)
            return drafts[key]

    def classic_models(scope, data, split):
        with classic_lock:
            if scope not in classic_cache:
                classic_cache[scope] = baselines(data, split)
                if len(classic_cache) > 4:
                    classic_cache.popitem(last=False)
            else:
                classic_cache.move_to_end(scope)
            return classic_cache[scope]

    @app.before_request
    def same_origin_write():
        if request.method == "POST" and request.headers.get("X-Workbench") != "1":
            abort(403)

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

    @app.get("/api/options")
    def options():
        return dict(devices=available_devices(), datasets=[[key, item[0]] for key, item in BUILT_INS.items()], activations=list(ACTIVATIONS),
                    algorithms=[dict(id=key, label=label, params=params) for key, (label, params) in ALGORITHMS.items()])

    @app.get("/api/datasets/<key>")
    def download_builtin(key):
        if key not in BUILT_INS:
            abort(404)
        return send_from_directory(DATASET_DIR, BUILT_INS[key][1], as_attachment=True)

    @app.post("/api/dataset")
    def dataset():
        key = request.form.get("dataset")
        if key in BUILT_INS:
            source, target = built_in(key)
        else:
            upload = request.files.get("file")
            if not upload or not upload.filename.lower().endswith(".csv"):
                raise ValueError("Select a CSV file.")
            blob = upload.stream.read(16 * MB + 1)
            if len(blob) > 16 * MB:
                abort(413, "Maximum CSV size is 16 MiB.")
            source = Source.read(filename(upload.filename), blob)
            target = source.table.columns[-1]
        token = token_hex(16)
        with drafts_lock:
            drafts[token] = source
            if len(drafts) > 8:
                drafts.popitem(last=False)
        return dict(source=token, task="classification" if key == "iris" else "regression",
                    builtin=key if key in BUILT_INS else None, **source_view(source, target))

    @app.post("/api/dataset/selection")
    def select_fields():
        form = body()
        _, summary, error = selection(draft(form), form)
        return (dict(**summary, error=error), 400) if error else summary

    @app.post("/api/config/import")
    def import_config():
        return import_configuration(body())

    @app.post("/api/config/preview")
    def config_preview():
        form = body()
        data, summary, error = selection(draft(form), form)
        if error:
            return dict(**summary, error=error), 400
        config = parse_config(form)
        if config.algorithm == "mlp":
            resolve_device(config.device)
        split = config.split(data)
        folds = fold_splits(data, config, split)
        distribution = [[label, *[int((data.values[ids.numpy(),-1]==i).sum()) for ids in split.ids]] for i,label in enumerate(data.classes)]
        exported = configuration(data, config, form.get("drop") is True)
        return dict(config=exported, python=python_script(exported), distribution=distribution,
                    trials=trial_count(config) if search_enabled(config) else 0, folds=len(folds))

    @app.get("/api/models")
    def list_models():
        return manager().list()

    @app.post("/api/models")
    def submit_model():
        form = body()
        data, summary, error = selection(draft(form), form)
        if error:
            return dict(**summary, error=error), 400
        config = parse_config(form)
        return {"id": manager().submit(data, config)}, 201

    @app.get("/api/models/<run_id>")
    def model_details(run_id):
        try:
            return manager().details(run_id)
        except KeyError:
            abort(404, "Model not found.")

    @app.get("/api/models/<run_id>/config")
    def model_config(run_id):
        try:
            data, config = manager().config_inputs(run_id)
        except KeyError:
            abort(404, "Model not found.")
        return configuration(data, config, bool(data.dropped))

    @app.post("/api/models/<run_id>/<action>")
    def model_action(run_id, action):
        if action not in ("rename", "pause", "resume", "delete"):
            abort(404)
        name = body().get("name") if action == "rename" else None
        if action == "rename":
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
                raise ValueError("Enter a model name from 1 to 80 characters.")
            name = name.strip()
        try:
            manager().change(run_id, action, name)
        except KeyError:
            abort(404, "Model not found.")
        return {}, 200

    @app.get("/api/models/<run_id>/evaluation")
    @app.post("/api/models/<run_id>/predict")
    def model_evaluation(run_id):
        try:
            data, config, scope, related = manager().evaluation_inputs(run_id)
        except KeyError:
            abort(404, "Model not found.")
        split = config.split(data)
        runs = {row["id"]: load_result(row["result"]) for row in related}
        names = {row["id"]: f"{ALGORITHMS[runs[row['id']].get('algorithm', 'mlp')][0]}: {row['name']}"
                 for row in related}
        classic = None if config.task == "classification" else classic_models(scope, data, split)
        if request.method == "GET":
            if config.task == "classification":
                view = classifier_evaluation(data, split, runs, names, request.args.get("model", run_id))
            else:
                view = evaluation_view(run_id, data, split, runs, classic, names)
            selected = runs.get(view["model"], {})
            return dict(view, cv=cv_summary(selected.get("cv_folds", [])))
        values = body().get("values")
        if (not isinstance(values, list) or len(values) != len(data.features)
                or any(type(v) not in (int, float) or not -FLOAT_LIMIT <= v <= FLOAT_LIMIT for v in values)):
            raise ValueError("Enter a finite number for every feature.")
        if config.task == "classification":
            return classifier_predictions(data,split,runs,names,values)
        return {"predictions": [(names.get(key, key), value)
                                for key, value in predict_sample(values, runs, classic)]}

    def start_manager():
        if "run_manager" not in app.extensions:
            app.extensions["run_manager"] = RunManager(database)
        return manager()

    app.extensions["start_manager"] = start_manager
    return app


def main():
    torch.set_num_threads(1)
    app = create_app()
    server = create_server(app, listen="127.0.0.1:8502", max_request_body_size=app.config["MAX_CONTENT_LENGTH"])
    manager = app.extensions["start_manager"]()
    try:
        print("127.0.0.1:8502", flush=True)
        server.run()
    finally:
        manager.close()
        server.close()
