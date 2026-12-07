# Regression Workbench

```sh
uv run ai-system
```

Open <http://127.0.0.1:8502>. The Vue interface is served locally. Training and inference run on the CPU.

Use the housing demo or upload a numeric regression CSV (UTF-8 or GB18030, up to 16 MiB). Select input features and one target, confirm the split, configure the MLP, and train. Evaluation compares the MLP with linear regression, KNN, a decision tree, and a random forest on the same test set.

Saved MLPs are stored in `runs/experiments.sqlite3` and appear in Evaluation for the same data, fields, and split. `data/diabetes_progression.csv` is an additional upload sample.

| Path | Contents |
| --- | --- |
| `frontend/` | Vue source and build configuration |
| `src/ai_system/` | Local server, training, evaluation, and packaged assets |
| `tests/` | Workflow tests |
