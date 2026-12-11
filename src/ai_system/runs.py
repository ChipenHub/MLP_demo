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
                CREATE INDEX IF NOT EXISTS runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS runs_scope ON runs(scope, status);
                CREATE INDEX IF NOT EXISTS events_run ON events(run_id, seq);
            """)
            if "actual_device" not in {col["name"] for col in db.execute("PRAGMA table_info(runs)")}:
                db.execute("ALTER TABLE runs ADD COLUMN actual_device TEXT")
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
            self.event(db, run_id, "Queued")
            self.condition.notify()
        return run_id

    def summary(self, row):
        item = dict(row)
        config = json.loads(item.pop("config"))
        item["epochs"] = config["epochs"]
        item["activation"] = config["activation"]
        item["algorithm"] = config.get("algorithm", "mlp")
        item["algorithm_label"] = ALGORITHMS[item["algorithm"]][0]
        item["can_pause"] = row["status"] == "Queued" or (row["status"] == "Running" and item["algorithm"] == "mlp")
        if row["id"] == self.active and self.live_history:
            item["epoch"] = len(self.live_history)
        return item

    def list(self):
        with self.condition, self.db() as db:
            return [self.summary(row) for row in db.execute(f"SELECT {SUMMARY} FROM runs ORDER BY rowid DESC")]

    def details(self, run_id):
        with self.condition, self.db() as db:
            row = db.execute(f"SELECT {SUMMARY}, actual_device, target, features, total, history FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            item = self.summary(row)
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
                db.execute("UPDATE runs SET checkpoint = ?, history = ?, epoch = ? WHERE id = ?",
                           (pack(snapshot()), json.dumps(history), len(history), run_id))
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

    def train(self, row):
        run_id = row["id"]
        try:
            data = unpack_data(row)
            config = RunConfig(**json.loads(row["config"]))
            if config.algorithm == "mlp":
                checkpoint = unpack(row["checkpoint"]) if row["checkpoint"] else None
                device = resolve_device(config.device)
                with self.db() as db:
                    db.execute("UPDATE runs SET actual_device = ? WHERE id = ?", (device.type, run_id))
                result = fit(data, config, lambda history, snapshot: self.progress(run_id, history, snapshot), checkpoint, device)
                history = result.pop("history")
                best = result["state"]["epoch"]
                epoch = len(history)
            else:
                result = fit_classical(data, config)
                result.update(algorithm=config.algorithm, estimator=skops.io.dumps(result.pop("model")))
                history, best, epoch = [], None, 1
            blob = pack(result)
            with self.condition, self.db() as db:
                updated = db.execute("""UPDATE runs SET result = ?, checkpoint = NULL, history = ?, epoch = ?, best = ?, mae = ?
                                       WHERE id = ?""", (blob, json.dumps(history), epoch, best, result["mae"], run_id))
                if updated.rowcount:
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
