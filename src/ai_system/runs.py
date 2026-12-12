import json
import logging
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from io import BytesIO
from secrets import token_hex
from threading import Condition, Thread

import numpy as np
import skops.io
import torch

from .classical import ALGORITHMS, fit_classical
from .data import Dataset
from .experiments import fold_splits, heldout_metrics, schedule, search_enabled, trial_configs, trial_count
from .training import RunConfig, fit, resolve_device

CHECKPOINT_EVERY = 10
SUMMARY = "id, name, dataset, status, created, config, epoch, best, mae, error"
LOG = logging.getLogger(__name__)
BOOSTING_TYPES = ["sklearn._loss.link.IdentityLink", "sklearn._loss.link.Interval", "sklearn._loss.loss.HalfSquaredError",
                  "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
                  "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def pack(record):
    buffer = BytesIO()
    torch.save(record, buffer)
    return buffer.getvalue()


def unpack(blob):
    return torch.load(BytesIO(blob), map_location="cpu", weights_only=True)


def load_result(blob):
    result = unpack(blob)
    if "estimator" in result:
        trusted = BOOSTING_TYPES if result["algorithm"] == "boosting" else []
        result["model"] = skops.io.loads(result.pop("estimator"), trusted=trusted)
    return result


def pack_data(data):
    buffer = BytesIO()
    np.savez(buffer, values=data.values, rows=data.rows, classes=np.asarray(data.classes,dtype=str))
    return buffer.getvalue()


def unpack_data(row):
    with np.load(BytesIO(row["data"]), allow_pickle=False) as arrays:
        return Dataset(row["dataset"], row["digest"], row["total"], row["target"], json.loads(row["features"]),
                       arrays["values"], arrays["rows"], tuple(arrays["classes"].tolist()) if "classes" in arrays else ())


class TrainingStopped(Exception):
    pass


class RunManager:
    def __init__(self, path):
        self.path = path
        self.condition = Condition()
        self.closing = False
        self.active = None
        self.active_unit = None
        self.live_history = []
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE,
                    dataset TEXT NOT NULL, digest TEXT NOT NULL, total INTEGER NOT NULL,
                    target TEXT NOT NULL, features TEXT NOT NULL, scope TEXT NOT NULL,
                    data BLOB NOT NULL, config TEXT NOT NULL, created TEXT NOT NULL,
                    status TEXT NOT NULL, epoch INTEGER NOT NULL DEFAULT 0,
                    history TEXT NOT NULL DEFAULT '[]', checkpoint BLOB, result BLOB,
                    best INTEGER, mae REAL, error TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    time TEXT NOT NULL, event TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_units (
                    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL, number INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'Queued',
                    epoch INTEGER NOT NULL DEFAULT 0, score REAL, metrics TEXT, error TEXT,
                    checkpoint BLOB, result BLOB, PRIMARY KEY (run_id, kind, number)
                );
                CREATE INDEX IF NOT EXISTS runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS runs_scope ON runs(scope, status);
                CREATE INDEX IF NOT EXISTS events_run ON events(run_id, seq);
            """)
            if "actual_device" not in {col["name"] for col in db.execute("PRAGMA table_info(runs)")}:
                db.execute("ALTER TABLE runs ADD COLUMN actual_device TEXT")
            db.execute("UPDATE run_units SET status = 'Paused' WHERE status = 'Running'")
            for row in db.execute("SELECT id FROM runs WHERE status IN ('Running', 'Pausing')").fetchall():
                self.transition(db, row["id"], "Paused", "Interrupted; last checkpoint retained")
        self.worker = Thread(target=self.work, name="model-training", daemon=True)
        self.worker.start()

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @staticmethod
    def event(db, run_id, event):
        db.execute("INSERT INTO events(run_id, time, event) VALUES (?, ?, ?)", (run_id, timestamp(), event))

    def transition(self, db, run_id, status, event=None):
        db.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))
        self.event(db, run_id, event or status)

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify()
        self.worker.join()

    def submit(self, data, config):
        if config.algorithm == "mlp":
            resolve_device(config.device)
        split = config.split(data)
        folds = fold_splits(data, config, split)
        blob = pack_data(data)
        with self.condition, self.db() as db:
            while True:
                run_id = token_hex(8)
                if not db.execute("SELECT 1 FROM runs WHERE id = ? OR name_key = ?", (run_id, run_id)).fetchone():
                    break
            db.execute("""INSERT INTO runs(id, name, name_key, dataset, digest, total, target, features, scope,
                           data, config, created, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Queued')""",
                       (run_id, run_id, run_id, data.name, data.digest, data.total, data.target, json.dumps(data.features),
                        data.scope(split), blob, json.dumps(asdict(config)), timestamp()))
            if search_enabled(config) or folds:
                db.executemany("INSERT INTO run_units(run_id, kind, number) VALUES (?, ?, ?)",
                               [(run_id, "trial", i + 1) for i in range(trial_count(config))] +
                               [(run_id, "fold", i + 1) for i in range(len(folds))])
            self.event(db, run_id, "Queued")
            self.condition.notify()
        return run_id

    def unit_summaries(self, db, run_id=None):
        columns = "run_id, kind, number, status, epoch, score, metrics, error"
        where, args = ("WHERE run_id = ?", (run_id,)) if run_id else ("", ())
        grouped = {}
        for row in db.execute(f"SELECT {columns} FROM run_units {where} ORDER BY number", args):
            unit = dict(row)
            key = unit.pop("run_id")
            if key == self.active and (unit["kind"], unit["number"]) == self.active_unit and self.live_history:
                unit["epoch"] = len(self.live_history)
            if unit["metrics"]:
                unit["metrics"] = json.loads(unit["metrics"])
            grouped.setdefault(key, {}).setdefault(unit["kind"], []).append(unit)
        return grouped

    def summary(self, row, units=None):
        item = dict(row)
        config = json.loads(item.pop("config"))
        item["epochs"] = config["epochs"]
        item["activation"] = config["activation"]
        item["algorithm"] = config.get("algorithm", "mlp")
        item["algorithm_label"] = ALGORITHMS[item["algorithm"]][0]
        item["can_pause"] = row["status"] == "Queued" or (row["status"] == "Running" and item["algorithm"] == "mlp")
        if units:
            settings = RunConfig(**config)
            trials = units.get("trial", [])
            if search_enabled(settings):
                for unit, choice in zip(trials, trial_configs(settings)):
                    unit.update(seed=choice.fit_seed, rate=choice.rate, dropout=choice.dropout)
                    if row["status"] == "Pausing" and unit["status"] == "Running":
                        unit["status"] = "Pausing"
                item["trials"] = trials
            if "fold" in units:
                item["folds"] = units["fold"]
            item["units_done"] = sum(unit["status"] in ("Completed", "Failed")
                                     for phase in units.values() for unit in phase)
            item["units_total"] = sum(map(len, units.values()))
            scores = [(unit["score"], unit["number"]) for unit in trials if unit["score"] is not None]
            if search_enabled(settings) and scores:
                item["best_trial"] = min(scores)[1]
        if row["id"] == self.active and self.live_history:
            item["epoch"] = len(self.live_history)
            if self.active_unit:
                item["active_unit"] = list(self.active_unit)
        return item

    def list(self):
        with self.condition, self.db() as db:
            units = self.unit_summaries(db)
            return [self.summary(row, units.get(row["id"]))
                    for row in db.execute(f"SELECT {SUMMARY} FROM runs ORDER BY rowid DESC")]

    def details(self, run_id):
        with self.condition, self.db() as db:
            row = db.execute(f"SELECT {SUMMARY}, actual_device, target, features, total, history FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            item = self.summary(row, self.unit_summaries(db, run_id).get(run_id))
            item["config"] = json.loads(row["config"])
            item["features"] = json.loads(row["features"])
            item["history"] = list(self.live_history) if run_id == self.active else json.loads(row["history"])
            item["events"] = [list(event) for event in db.execute("SELECT time, event FROM events WHERE run_id = ? ORDER BY seq DESC", (run_id,))]
            return item

    def change(self, run_id, action, name=None):
        with self.condition, self.db() as db:
            row = db.execute("SELECT status, name, config FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            status = row["status"]
            if action == "rename":
                if name == row["name"]:
                    return
                if db.execute("SELECT 1 FROM runs WHERE id != ? AND name_key = ?", (run_id, name.casefold())).fetchone():
                    raise ValueError("That model name is already in use.")
                db.execute("UPDATE runs SET name = ?, name_key = ? WHERE id = ?", (name, name.casefold(), run_id))
                self.event(db, run_id, f"Renamed to {name}")
            elif action == "pause" and (status == "Queued" or
                                        status == "Running" and json.loads(row["config"]).get("algorithm", "mlp") == "mlp"):
                self.transition(db, run_id, "Paused" if status == "Queued" else "Pausing")
            elif action == "resume" and status == "Paused":
                config = RunConfig(**json.loads(row["config"]))
                if config.algorithm == "mlp":
                    resolve_device(config.device)
                self.transition(db, run_id, "Queued", "Queued to resume")
            elif action == "delete":
                db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            else:
                raise ValueError(f"Cannot {action} a model with status {status}.")
            self.condition.notify()

    def config_inputs(self, run_id):
        with self.db() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return unpack_data(row), RunConfig(**json.loads(row["config"]))

    def evaluation_inputs(self, run_id):
        with self.db() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            if row["status"] != "Completed":
                raise ValueError("Training is not complete.")
            related = db.execute("SELECT id, name, result FROM runs WHERE scope = ? AND status = 'Completed' ORDER BY rowid DESC",
                                 (row["scope"],)).fetchall()
        return unpack_data(row), RunConfig(**json.loads(row["config"])), row["scope"], related

    def progress(self, run_id, history, snapshot):
        with self.condition, self.db() as db:
            row = db.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise TrainingStopped
            self.live_history = list(history)
            pausing = row["status"] == "Pausing" or self.closing
            if pausing or len(history) % CHECKPOINT_EVERY == 0:
                checkpoint = pack(snapshot())
                if self.active_unit:
                    db.execute("""UPDATE run_units SET checkpoint = ?, epoch = ?, status = ?
                                  WHERE run_id = ? AND kind = ? AND number = ?""",
                               (checkpoint, len(history), "Paused" if pausing else "Running", run_id, *self.active_unit))
                else:
                    db.execute("UPDATE runs SET checkpoint = ?, history = ?, epoch = ? WHERE id = ?",
                               (checkpoint, json.dumps(history), len(history), run_id))
            if pausing:
                self.transition(db, run_id, "Paused")
        if pausing:
            raise TrainingStopped

    def work(self):
        while True:
            with self.condition:
                if self.closing:
                    return
                with self.db() as db:
                    row = db.execute("SELECT * FROM runs WHERE status = 'Queued' ORDER BY rowid LIMIT 1").fetchone()
                    if row:
                        self.active = row["id"]
                        self.live_history = json.loads(row["history"])
                        self.transition(db, self.active, "Running")
                if not row:
                    self.condition.wait()
                    continue
            self.train(row)

    def fit_unit(self, run_id, data, config, checkpoint, split=None, evaluate_test=True):
        if config.algorithm == "mlp":
            device = resolve_device(config.device)
            with self.db() as db:
                db.execute("UPDATE runs SET actual_device = ? WHERE id = ?", (device.type, run_id))
            return fit(data, config, lambda history, snapshot: self.progress(run_id, history, snapshot),
                       checkpoint, device, split=split, evaluate_test=evaluate_test)
        return fit_classical(data, config, split=split, evaluate_test=evaluate_test)

    @staticmethod
    def pack_result(result, algorithm):
        if algorithm != "mlp":
            result = dict(result)
            result.update(algorithm=algorithm, estimator=skops.io.dumps(result.pop("model")))
        return pack(result)

    def run_unit(self, run_id, data, unit):
        key = (run_id, unit.kind, unit.number)
        with self.condition, self.db() as db:
            parent = db.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if parent is None:
                raise TrainingStopped
            if self.closing or parent["status"] == "Pausing":
                self.transition(db, run_id, "Paused")
                stopped = True
            else:
                stopped = False
                row = db.execute("SELECT status, checkpoint FROM run_units WHERE run_id = ? AND kind = ? AND number = ?", key).fetchone()
                if row["status"] in ("Completed", "Failed"):
                    return
                db.execute("UPDATE run_units SET status = 'Running' WHERE run_id = ? AND kind = ? AND number = ?", key)
                self.active_unit = (unit.kind, unit.number)
                self.live_history = []
        if stopped:
            raise TrainingStopped

        try:
            checkpoint = unpack(row["checkpoint"]) if row["checkpoint"] else None
            result = self.fit_unit(run_id, data, unit.config, checkpoint, unit.split, evaluate_test=False)
            score, metrics, blob = None, None, None
            if unit.kind == "trial":
                score = result.get("validation_loss", result.get("validation_mae"))
                blob = self.pack_result(result, unit.config.algorithm)
            else:
                metrics = json.dumps(dict(number=unit.number, count=len(unit.split.ids[2]),
                                          scores=heldout_metrics(data, unit.split, result)))
            epoch = len(result["history"]) if "history" in result else 1
            with self.condition, self.db() as db:
                db.execute("""UPDATE run_units SET status = 'Completed', epoch = ?, score = ?, metrics = ?,
                              result = ?, checkpoint = NULL WHERE run_id = ? AND kind = ? AND number = ?""",
                           (epoch, score, metrics, blob, *key))
                if unit.kind == "trial":
                    db.execute("""UPDATE run_units SET result = NULL WHERE run_id = ? AND kind = 'trial'
                                  AND result IS NOT NULL AND number != (SELECT number FROM run_units
                                  WHERE run_id = ? AND kind = 'trial' AND score IS NOT NULL
                                  ORDER BY score, number LIMIT 1)""", (run_id, run_id))
        except TrainingStopped:
            raise
        except Exception as exc:
            LOG.exception("%s %s failed for %s", unit.kind, unit.number, run_id)
            error = str(exc) if isinstance(exc, ValueError) else "Training failed."
            with self.condition, self.db() as db:
                db.execute("""UPDATE run_units SET status = 'Failed', error = ?, epoch = MAX(epoch, ?), checkpoint = NULL
                              WHERE run_id = ? AND kind = ? AND number = ?""", (error, len(self.live_history), *key))
            if unit.kind == "fold":
                raise ValueError(f"CV fold {unit.number}: {error}") from exc
        finally:
            with self.condition:
                self.active_unit = None
                self.live_history = []

    def run_experiment(self, run_id, data, config):
        split = config.split(data)

        def winner():
            with self.db() as db:
                row = db.execute("SELECT number, result FROM run_units WHERE run_id = ? AND kind = 'trial' AND result IS NOT NULL",
                                 (run_id,)).fetchone()
                if row is None:
                    if db.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone() is None:
                        raise TrainingStopped
                    if not search_enabled(config):
                        failure = db.execute("SELECT error FROM run_units WHERE run_id = ? AND kind = 'trial'", (run_id,)).fetchone()
                        raise ValueError(failure["error"])
                    raise ValueError("Every trial failed. See the trial details for errors.")
            return row["number"], load_result(row["result"])

        result = schedule(data, config, split, lambda unit: self.run_unit(run_id, data, unit), winner)
        result["mae"] = heldout_metrics(data, split, result).get("MAE")
        with self.db() as db:
            result["cv_folds"] = [json.loads(row["metrics"]) for row in db.execute(
                "SELECT metrics FROM run_units WHERE run_id = ? AND kind = 'fold' ORDER BY number", (run_id,))]
        return result

    def train(self, row):
        run_id = row["id"]
        try:
            data = unpack_data(row)
            config = RunConfig(**json.loads(row["config"]))
            if search_enabled(config) or config.cv_folds:
                result = self.run_experiment(run_id, data, config)
            else:
                checkpoint = unpack(row["checkpoint"]) if row["checkpoint"] else None
                result = self.fit_unit(run_id, data, config, checkpoint)
            history = result.pop("history", [])
            best, epoch = (result["state"]["epoch"], len(history)) if history else (None, 1)
            blob = self.pack_result(result, config.algorithm)
            with self.condition, self.db() as db:
                updated = db.execute("""UPDATE runs SET result = ?, checkpoint = NULL, history = ?, epoch = ?, best = ?, mae = ?
                                       WHERE id = ?""", (blob, json.dumps(history), epoch, best, result["mae"], run_id))
                if updated.rowcount:
                    db.execute("UPDATE run_units SET result = NULL WHERE run_id = ? AND result IS NOT NULL", (run_id,))
                    self.transition(db, run_id, "Completed")
        except TrainingStopped:
            pass
        except Exception as exc:
            LOG.exception("Training failed for %s", run_id)
            error = str(exc) if isinstance(exc, ValueError) else "Training failed."
            with self.condition, self.db() as db:
                updated = db.execute("UPDATE runs SET error = ?, history = ?, epoch = ? WHERE id = ?",
                                     (error, json.dumps(self.live_history), len(self.live_history), run_id))
                if updated.rowcount:
                    self.transition(db, run_id, "Failed")
        finally:
            with self.condition:
                self.active = None
                self.live_history = []
