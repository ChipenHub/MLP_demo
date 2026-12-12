import json
import re
import subprocess
import sys
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import torch

from ai_system.classical import ALGORITHMS
from ai_system.data import BUILT_INS, Dataset, built_in
from ai_system.evaluation import baselines, compare, regression_diagnostics
from ai_system.experiments import fold_splits
from ai_system.runs import RunManager, unpack
from ai_system.training import ACTIVATIONS, RunConfig, fit, infer
from ai_system.web import create_app

CONFIG = dict(train=70, validation=15, seed=42, hidden=[32, 16], activation="ReLU", epochs=12, rate=0.001)
HEADERS = {"X-Workbench": "1"}


class WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = create_app(Path(temp.name) / "runs.sqlite3")
        self.app.testing = True
        self.manager = self.app.extensions["start_manager"]()
        self.addCleanup(self.shutdown)
        self.client = self.app.test_client()

    def shutdown(self):
        self.manager.close()

    def post(self, route, data, status=200, form=False):
        kwargs = {"data" if form else "json": data}
        response = self.client.post(f"/api/{route}", headers=HEADERS, **kwargs)
        self.assertEqual(response.status_code, status, response.get_data(as_text=True))
        return response.json

    def source(self, key="housing"):
        data = self.post("dataset", {"dataset": key}, form=True)
        return dict(source=data["source"], target=data["target"], features=[f for f in data["columns"] if f != data["target"]])

    def train(self, **config):
        return self.post("models", {**self.source(), **CONFIG, **config}, 201)["id"]

    def status(self, identifier, expected, timeout=45):
        deadline = monotonic() + timeout
        while True:
            item = self.client.get(f"/api/models/{identifier}").json
            if item["status"] == expected:
                return item
            if item["status"] == "Failed" or monotonic() >= deadline:
                self.fail(f"Expected {expected}, found {item['status']}: {item['error']}")
            sleep(0.015)

    def test_uploaded_classification_roundtrip(self):
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        table = iris.data.copy()
        table["species"] = iris.target.map(dict(enumerate(iris.target_names)))
        for labels in (table.species, (iris.target > 0).astype(int)):
            table["species"] = labels
            blob = table.to_csv(index=False).encode()
            upload = self.post("dataset", {"file":(BytesIO(blob),"flowers.csv")},form=True)
            form = dict(**CONFIG,source=upload["source"],target="species",features=list(iris.data.columns),
                        task="classification",drop=False)
            exported = self.post("config/preview",form)
            self.assertTrue(all(min(row[1:])>0 for row in exported["distribution"]))
            self.assertEqual(self.post("config/import",exported["config"])["training"]["task"],"classification")
            model = self.post("models",form,201)["id"]
            self.status(model,"Completed")
            score = self.client.get(f"/api/models/{model}/evaluation").json
            self.assertEqual(sum(score["counts"]),23)
            prediction = self.post(f"models/{model}/predict",{"values":iris.data.iloc[0].tolist()})["predictions"][0]
            self.assertIn(prediction[1],score["classes"])
            self.assertAlmostEqual(sum(prediction[2:]),1,places=5)
            with TemporaryDirectory() as temp:
                script = Path(temp)/"run.py"
                script.write_text(exported["python"],encoding="utf8")
                (script.parent/"flowers.csv").write_bytes(blob)
                report = json.loads(subprocess.check_output([sys.executable,str(script)]))
                self.assertAlmostEqual(report["accuracy"],score["scores"][0][1],places=6)

    def test_invalid_classification_input(self):
        blob = b"x,label\n1,001\n2,001\n3,001\n4,1\n5,1\n6,1\n?,1\n7,\n"
        source = self.post("dataset",{"file":(BytesIO(blob),"example.csv")},form=True)
        form = dict(source=source["source"],features=["x"],target="label",task="classification")
        summary = self.post("dataset/selection",form,400)
        self.assertEqual(summary["invalid_rows"],[7,8])
        self.assertEqual(summary["classes"],[["001",3],["1",3]])
        rare = self.post("dataset",{"file":(BytesIO(blob+b"8,rare\n"),"rare.csv")},form=True)
        self.assertIn("rare",self.post("dataset/selection",{**form,"source":rare["source"]},400)["error"])

    def test_builtin_iris_matches_uploaded_csv_and_records_device(self):
        builtin = self.post("dataset", {"dataset": "iris"}, form=True)
        with self.client.get("/api/datasets/iris") as response:
            blob = response.get_data()
        upload = self.post("dataset", {"file": (BytesIO(blob), "flowers.csv")}, form=True)
        self.assertEqual(builtin["task"], "classification")
        self.assertEqual(builtin["preview"], upload["preview"])
        fields = dict(**CONFIG, target=builtin["target"], features=builtin["columns"][:-1],
                      task=builtin["task"], device="cpu")
        runs = []
        for source in (builtin, upload):
            form = dict(**fields, source=source["source"])
            identifier = self.post("models", form, 201)["id"]
            details = self.status(identifier, "Completed")
            self.assertEqual(details["actual_device"], "cpu")
            runs.append(details)
        self.assertEqual(runs[0]["history"], runs[1]["history"])
        self.assertEqual(self.client.get(f"/api/models/{runs[0]['id']}/config").json["builtin"], "iris")
        devices = self.client.get("/api/options").json["devices"]
        for name, available in devices.items():
            if not available:
                self.post("models", {**form, "device": name}, 400)

    def test_assets_and_available_datasets(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)
            html = response.get_data(as_text=True)
        self.assertIn('lang="en"', html)
        assets = re.findall(r'"(/assets/[^" ]+\.(?:js|css))"', html)
        self.assertEqual(len(assets), 2)
        for url in assets:
            with self.client.get(url) as asset:
                self.assertEqual(asset.status_code, 200)
        options = self.client.get("/api/options").json
        self.assertEqual(len(options["datasets"]), 4)
        self.assertEqual(options["activations"], list(ACTIVATIONS))
        for key in BUILT_INS:
            self.assertTrue(self.source(key)["features"])

    def test_model_management_evaluation_and_pagination(self):
        one, two = self.train(), self.train(activation="Tanh")
        self.assertRegex(one, r"^[0-9a-f]{16}$")
        self.assertNotEqual(one, two)
        completed = self.status(one, "Completed")
        devices = self.client.get("/api/options").json["devices"]
        expected_device = next(name for name in ("cuda", "mps", "cpu") if devices[name])
        self.assertEqual(completed["actual_device"], expected_device)
        self.status(two, "Completed")
        self.assertEqual(completed["name"], one)
        self.assertEqual(completed["best"], min(completed["history"], key=lambda row: row[2])[0])
        self.post(f"models/{one}/rename", {"name": "Housing run"})
        self.post(f"models/{two}/rename", {"name": "housing RUN"}, 400)
        result = self.client.get(f"/api/models/{one}/evaluation").json
        self.assertEqual(len(result["models"]), 4)
        self.assertEqual({key for key, _ in result["models"]}, {one, two, "Mean baseline", "Linear regression"})
        self.assertEqual(len(result["rows"]), 10)
        self.assertEqual(result["count"], 75)
        expanded = self.client.get(f"/api/models/{one}/evaluation?expanded=1&page=2&model={two}").json
        self.assertEqual(len(expanded["rows"]), 25)
        self.assertEqual(expanded["page"], 2)
        self.assertEqual(expanded["pages"], 3)
        self.assertEqual(expanded["model"], two)
        _, _, _, records = self.manager.evaluation_inputs(one)
        record = unpack(next(row["result"] for row in records if row["id"] == one))
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in record["state"]["weights"].values()))
        prediction = dict(self.post(f"models/{one}/predict", {"values": result["defaults"]})["predictions"])
        self.assertAlmostEqual(prediction["MLP: Housing run"], infer(record, [result["defaults"]])[0])
        self.post(f"models/{one}/delete", {})
        self.assertEqual(self.client.get(f"/api/models/{one}").status_code, 404)
        self.assertEqual(len(self.client.get("/api/models").json), 1)

    def action_at_first_epoch(self, action):
        entered, release = Event(), Event()
        progress = self.manager.progress

        def hold(run_id, history, snapshot):
            if len(history) == 1:
                entered.set()
                release.wait(timeout=5)
            return progress(run_id, history, snapshot)

        with patch.object(self.manager, "progress", hold):
            try:
                identifier = self.train()
                self.assertTrue(entered.wait(timeout=45))
                self.post(f"models/{identifier}/{action}", {})
            finally:
                release.set()
        return identifier

    def test_pause_resume_and_restart_exactly_match_with_optimizer_and_rng(self):
        identifier = self.action_at_first_epoch("pause")
        paused = self.status(identifier, "Paused")
        self.assertEqual(paused["epoch"], 1)
        self.manager.close()
        self.manager = self.app.extensions["run_manager"] = RunManager(self.manager.path)
        self.assertEqual(self.status(identifier, "Paused")["history"], paused["history"])
        self.post(f"models/{identifier}/resume", {})
        resumed = self.status(identifier, "Completed")
        baseline = self.status(self.train(), "Completed")
        self.assertEqual(resumed["history"], baseline["history"])
        self.assertEqual(resumed["mae"], baseline["mae"])
        self.assertEqual([event for _, event in resumed["events"]],
                         ["Completed", "Running", "Queued to resume", "Paused", "Pausing", "Running", "Queued"])

    def test_interrupted_run_recovers_the_last_checkpoint(self):
        identifier = self.action_at_first_epoch("pause")
        self.status(identifier, "Paused")
        self.manager.close()
        with self.manager.db() as db:
            db.execute("UPDATE runs SET status = 'Running' WHERE id = ?", (identifier,))
        self.manager = self.app.extensions["run_manager"] = RunManager(self.manager.path)
        restored = self.status(identifier, "Paused")
        self.assertEqual(restored["epoch"], 1)
        self.assertEqual(restored["events"][0][1], "Interrupted; last checkpoint retained")
        self.post(f"models/{identifier}/resume", {})
        self.status(identifier, "Completed")

    def test_delete_running_and_keep_next_job(self):
        removed = self.action_at_first_epoch("delete")
        self.status(self.train(), "Completed")
        self.assertEqual(self.client.get(f"/api/models/{removed}").status_code, 404)

    def test_config_round_trip_and_standalone_training_for_all_algorithms(self):
        csv_file = Path(__file__).resolve().parents[1] / 'src' / 'ai_system' / 'datasets' / 'housing.csv'
        script_dir = self.manager.path.parent / 'standalone'
        script_dir.mkdir()
        (script_dir / csv_file.name).write_bytes(csv_file.read_bytes())
        source = self.source()
        for algorithm, (_, params) in ALGORITHMS.items():
            with self.subTest(algorithm=algorithm):
                form = {**source, **CONFIG, 'algorithm': algorithm}
                form['params'] = {key: min(default, low + 2) for key, _, default, low, _ in params}
                preview = self.post('config/preview', form)
                exported = preview['config']
                self.assertEqual(exported['builtin'], 'housing')
                self.assertEqual(exported['training']['algorithm'], algorithm)
                self.assertNotIn('source', exported)
                self.assertEqual(self.post('config/import', exported), exported)
                identifier = self.post('models', {**source, **exported['training']}, 201)['id']
                details = self.status(identifier, 'Completed')
                self.assertEqual(self.client.get(f'/api/models/{identifier}/config').json, exported)
                evaluation = self.client.get(f'/api/models/{identifier}/evaluation').json
                row = next(score for score in evaluation['scores'] if score[0].endswith(identifier))
                self.assertAlmostEqual(row[3], details['mae'])
                predicted = self.post(f'models/{identifier}/predict', {'values': evaluation['defaults']})
                self.assertTrue(all(value is not None for _, value in predicted['predictions']))
                script = script_dir / 'train.py'
                script.write_text(preview['python'], encoding='utf-8')
                result = subprocess.run([sys.executable, '-I', str(script)], cwd=script_dir.parent,
                                        capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertAlmostEqual(report['test_mae'], details['mae'])
                if algorithm == 'mlp':
                    self.assertEqual(report['best_epoch'], details['best'])

    def test_search_progress_pause_restart_and_cv_diagnostics(self):
        form = dict(**self.source(), **CONFIG, device="cpu", cv_folds=3,
                    search_seeds=[7, 21], search_rates=[0.001], search_dropouts=[0.2], patience=3)
        preview = self.post("config/preview", form)
        self.assertEqual((preview["trials"], preview["folds"]), (2, 3))
        self.assertEqual(self.post("config/import", preview["config"]), preview["config"])
        self.post("config/preview", {**form, "search_rates": [0.001 * n for n in range(1, 14)]}, 400)
        entered, release = Event(), Event()
        progress = self.manager.progress

        def hold(run_id, history, snapshot):
            if self.manager.active_unit == ("trial", 2) and len(history) == 2:
                entered.set()
                release.wait(timeout=15)
            progress(run_id, history, snapshot)

        with patch.object(self.manager, "progress", hold):
            identifier = self.post("models", form, 201)["id"]
            try:
                self.assertTrue(entered.wait(timeout=15))
                listing = self.client.get("/api/models").json[0]
                first, second = listing["trials"]
                self.assertEqual(first["status"], "Completed")
                self.assertEqual((second["status"], second["epoch"]), ("Running", 1))
                self.post(f"models/{identifier}/pause", {})
            finally:
                release.set()
            self.assertEqual(self.status(identifier, "Paused")["trials"][1]["epoch"], 2)

        self.manager.close()
        self.manager = self.app.extensions["run_manager"] = RunManager(self.manager.path)
        with patch.object(self.manager, "fit_unit", wraps=self.manager.fit_unit) as trained:
            self.post(f"models/{identifier}/resume", {})
            done = self.status(identifier, "Completed")
            self.assertEqual(trained.call_count, 4)  # resumed trial plus three folds, no rerun of trial 1
            self.assertTrue(all(call.kwargs["evaluate_test"] is False for call in trained.call_args_list))
            self.assertIn("dropout_rng", trained.call_args_list[0].args[3])
        self.assertEqual(done["trials"][0], first)
        self.assertEqual(done["units_done"], 5)
        self.assertEqual(done["best_trial"], min(done["trials"], key=lambda trial: trial["score"])["number"])
        result = self.client.get(f"/api/models/{identifier}/evaluation?feature=rooms").json
        self.assertEqual(sum(fold["count"] for fold in result["cv"]["folds"]), 425)
        self.assertEqual([row[0] for row in result["cv"]["summary"]], ["R²", "RMSE", "MAE"])
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["feature"], "rooms")
        self.assertEqual(sum(row[2] for row in diagnostics["histogram"]), 75)
        self.assertEqual(sum(row[2] for row in diagnostics["segments"]), 75)
        self.assertEqual(sorted(diagnostics["quantiles"]), diagnostics["quantiles"])
        prediction = self.post(f"models/{identifier}/predict", {"values": result["defaults"]})
        self.assertEqual(len(prediction["predictions"]), 3)

    def test_failed_candidate_does_not_block_other_trials(self):
        fit_unit = self.manager.fit_unit

        def fail_first(run_id, data, config, *args, **kwargs):
            if config.fit_seed == 7:
                raise ValueError("Unusable candidate.")
            return fit_unit(run_id, data, config, *args, **kwargs)

        with self.assertLogs("ai_system.runs", level="ERROR"), patch.object(self.manager, "fit_unit", fail_first):
            run = self.train(device="cpu", search_seeds=[7, 21])
            done = self.status(run, "Completed")
        self.assertEqual(done["best_trial"], 2)
        self.assertEqual(done["trials"][0]["error"], "Unusable candidate.")
        self.assertEqual([unit["status"] for unit in done["trials"]], ["Failed", "Completed"])

    def test_classification_and_classical_cross_validation(self):
        iris = self.post("models", {**self.source("iris"), **CONFIG, "task": "classification",
                                    "device": "cpu", "cv_folds": 3, "dropout": 0.1}, 201)["id"]
        tree = self.train(algorithm="tree", cv_folds=3)
        iris_run = self.status(iris, "Completed")
        self.assertNotIn("trials", iris_run)
        result = self.client.get(f"/api/models/{iris}/evaluation").json
        self.assertEqual([row[0] for row in result["cv"]["summary"]], ["Accuracy", "Macro F1"])
        self.assertEqual(sum(row[-1] for row in result["by_class"]), 23)
        self.assertEqual(sum(row[2] for row in result["calibration"]), 23)
        self.status(tree, "Completed")
        result = self.client.get(f"/api/models/{tree}/evaluation").json
        self.assertEqual(len(result["cv"]["folds"]), 3)
        self.assertEqual(len(result["scores"]), 3)

    def test_upload_consent_and_invalid_settings(self):
        source = self.post("dataset", {"file": (BytesIO(b"x,y\n1,2\n2,4\n3,6\n4,8\n5,10\n6,12\ninf,14\n"), "sample.csv")}, form=True)
        self.assertEqual(source["preview"][-1], [None, 14])
        fields = dict(source=source["source"], target="y", features=["x"])
        self.assertEqual(self.post("dataset/selection", fields, 400)["dropped"], 1)
        fields["drop"] = True
        self.assertEqual(self.post("dataset/selection", fields)["rows"], 6)
        exported = self.post('config/preview', {**fields, **CONFIG, 'train': 60, 'validation': 20})['config']
        self.assertIsNone(exported['builtin'])
        self.assertEqual(exported['dataset'], 'sample.csv')
        self.assertTrue(self.post('config/import', exported)['drop'])
        self.post('config/import', {**exported, 'version': 2}, 400)
        self.post('config/import', {**exported, 'target': 'x'}, 400)
        self.post("models", {**fields, **CONFIG, "train": 98, "validation": 2}, 400)
        self.post("models", {**fields, **CONFIG, "activation": "Softmax"}, 400)
        self.assertEqual(self.client.post("/api/models", json={}).status_code, 403)


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_activations_converge_on_housing(self):
        source, target = built_in("housing")
        data = Dataset.select(source, target, list(source.table.columns[:-1]))
        for activation in ACTIVATIONS:
            with self.subTest(activation=activation):
                config = RunConfig(**{**CONFIG, "activation": activation, "epochs": 60})
                record = fit(data, config, lambda *_: None)
                history = record["history"]
                self.assertEqual(record["state"]["activation"], activation)
                self.assertLess(min(row[2] for row in history), 0.5 * history[0][2])
                self.assertTrue(np.isfinite(record["mae"]))

    def test_epoch_checkpoint_restores_dropout_early_stop_and_lr_scheduler(self):
        source, target = built_in("housing")
        data = Dataset.select(source, target, list(source.table.columns[:-1]))
        config = RunConfig(**{**CONFIG, "rate": 0.0001, "epochs": 20}, dropout=0.25, patience=5,
                           min_delta=1.0, lr_patience=1, lr_factor=0.5)
        baseline = fit(data, config, lambda *_: None)
        checkpoint = None

        class Interrupted(Exception):
            pass

        def stop(history, snapshot):
            nonlocal checkpoint
            if len(history) == 3:
                checkpoint = snapshot()
                raise Interrupted

        with self.assertRaises(Interrupted):
            fit(data, config, stop)
        resumed = fit(data, config, lambda *_: None, checkpoint)
        self.assertEqual(resumed["history"], baseline["history"])
        self.assertEqual(resumed["mae"], baseline["mae"])
        self.assertEqual(len(resumed["history"]), 6)
        self.assertEqual(resumed["history"][3][3], config.rate * config.lr_factor)

    def test_fold_partition_and_constant_residuals(self):
        source, target = built_in("iris")
        data = Dataset.select(source, target, list(source.table.columns[:-1]), "classification")
        config = RunConfig(**CONFIG, task="classification", cv_folds=5)
        split = config.split(data)
        folds = fold_splits(data, config, split)
        development = set(torch.cat(split.ids[:2]).tolist())
        seen = set()
        for fold in folds:
            train, validation, heldout = (set(part.tolist()) for part in fold.ids)
            self.assertEqual(train | validation | heldout, development)
            self.assertFalse(train & validation or train & heldout or validation & heldout or seen & heldout)
            for part in (train, validation, heldout):
                self.assertEqual(set(data.values[list(part), -1]), {0, 1, 2})
            seen.update(heldout)
        self.assertEqual(seen, development)
        test = np.array([[1, 0], [1, 0]], dtype=np.float32)
        summary = regression_diagnostics(test, np.array([1e30, 1e30]), ["x"], 0)
        self.assertEqual(summary["histogram"], [[1e30, 1e30, 2]])
        self.assertEqual(len(summary["segments"]), 1)

    def test_classical_models_and_metrics_on_known_linear_data(self):
        values = np.arange(100, dtype=np.float32)
        data = Dataset("linear.csv", "linear", len(values), "y", ["x"],
                       np.column_stack((values, 2 * values + 3)), np.arange(1, 101))
        split = RunConfig(**CONFIG).split(data)
        test = data.values[split.ids[2].numpy()]
        classic = baselines(data, split)
        scores, outputs = compare(test, {}, classic)
        self.assertEqual(len(scores), 2)
        self.assertAlmostEqual(scores[0][1], 1)
        self.assertAlmostEqual(scores[0][3], 0)
        average = data.values[split.ids[0], -1].astype(float).mean()
        np.testing.assert_allclose(outputs["Mean baseline"][0], average)
        for values, _ in outputs.values():
            self.assertTrue(np.isfinite(values).all())
            self.assertEqual(len(values), len(test))
        constant = test.copy()
        constant[:, -1] = 1
        self.assertTrue(all(row[1] is None for row in compare(constant, {}, classic)[0]))
