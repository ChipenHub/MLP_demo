import re
import sqlite3
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import torch

from ai_system.evaluation import saved_models
from ai_system.training import infer
from ai_system.web import create_app


class WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.database = Path(temp.name) / "experiments.sqlite3"
        self.app = create_app(self.database)
        self.app.testing = True
        self.addCleanup(self.app.extensions["training_pool"].shutdown)
        self.client = self.app.test_client()

    def post(self, route, body, status=200, mode="demo"):
        response = self.client.post(f"/api/{mode}/{route}", json=body, headers={"X-Workbench": "1"})
        self.assertEqual(response.status_code, status, response.get_data(as_text=True))
        return response.json

    def preset(self):
        return self.post("data", {"target": "price_wan", "features": ["area_m2", "age_years", "rooms", "metro_km"], "preset": True})

    def train(self, epochs=4):
        run = self.post("train", {"epochs": epochs, "rate": 0.001})
        deadline = monotonic() + 10
        while run["running"] and monotonic() < deadline:
            sleep(0.02)
            run = self.client.get("/api/demo/train").json
        self.assertFalse(run["running"])
        self.assertIsNone(run["error"])
        self.assertEqual(len(run["history"]), epochs)
        self.assertEqual(run["best"], min(run["history"], key=lambda row: row[2])[0])
        return run

    def test_assets(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('lang="en"', html)
        assets = re.findall(r'"(/assets/[^" ]+\.(?:js|css))"', html)
        self.assertEqual(len(assets), 2)
        for url in assets:
            with self.client.get(url) as asset:
                self.assertEqual(asset.status_code, 200)
        response.close()

    def test_demo_training_evaluation_and_saved_cpu_model(self):
        self.assertEqual(self.client.get("/api/demo").json["unlocked"], 0)
        self.assertEqual(self.client.get("/api/demo/evaluation").status_code, 404)
        config = self.preset()
        self.assertEqual(config["split"]["counts"], [350, 75, 75])
        self.assertEqual(config["hidden"], [32, 16])
        self.assertEqual(config["unlocked"], 3)
        first = self.train()
        self.assertEqual(first["history"], self.train()["history"])
        result = self.client.get("/api/demo/evaluation").json
        self.assertEqual(len(result["models"]), 5)
        mlp = next(row for row in result["scores"] if row[0] == "Current MLP")
        self.assertAlmostEqual(mlp[3], first["mae"])
        self.assertEqual(len(result["rows"]), 25)
        self.assertEqual(result["pages"], 3)
        self.post("save", {"name": "Demo"})
        self.post("save", {"name": "Demo"}, status=409)
        saved = self.client.get("/api/demo/evaluation?model=Saved+MLP%3A+Demo&page=3").json
        self.assertEqual(saved["model"], "Saved MLP: Demo")
        self.assertEqual(saved["page"], 3)
        outputs = dict(self.post("predict", {"values": saved["defaults"]})["predictions"])
        self.assertEqual(outputs["Current MLP"], outputs["Saved MLP: Demo"])
        with closing(sqlite3.connect(self.database)) as db:
            scope = db.execute("SELECT scope FROM models").fetchone()[0]
        state = saved_models(self.database, scope)["Saved MLP: Demo"]["state"]
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in state["weights"].values()))
        self.assertEqual(infer({"state": state}, [saved["defaults"]])[0], outputs["Saved MLP: Demo"])
        self.assertEqual(self.post("network", {"hidden": [32, 16]})["unlocked"], 4)
        self.assertEqual(self.post("network", {"hidden": [8]})["unlocked"], 3)
        self.assertEqual(self.client.get("/api/demo/evaluation").status_code, 404)

    def test_csv_cleaning_and_workspace_isolation(self):
        self.preset()
        response = self.client.post("/api/csv/upload", headers={"X-Workbench": "1"}, data={
            "file": (BytesIO(b"x,y\n1,2\n2,4\n3,6\n4,8\n5,10\n6,12\ninf,14\n"), "sample.csv"),
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["source"]["preview"][-1], [None, 14])
        body = {"target": "y", "features": ["x"], "confirm": True}
        self.assertEqual(self.post("data", body, 400, "csv")["selection"]["dropped"], 1)
        self.assertEqual(self.post("data", {**body, "drop": True}, mode="csv")["unlocked"], 1)
        self.post("split", {"train": 98, "validation": 2, "seed": 42}, 400, "csv")
        self.assertEqual(self.post("split", {"train": 60, "validation": 20, "seed": 7, "confirm": True}, mode="csv")["split"]["counts"], [3, 1, 2])
        self.assertEqual(self.client.get("/api/demo").json["unlocked"], 3)
        self.assertEqual(self.app.test_client().get("/api/csv").json["source"], None)
        self.assertEqual(self.app.test_client().post("/api/demo/data", json={}).status_code, 403)
