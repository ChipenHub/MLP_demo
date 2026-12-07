# Regression Workbench

```sh
uv run ai-system
```

Open <http://127.0.0.1:8502>. Training and inference run locally on the CPU.

From **Models**, open **New model**. Upload a numeric regression CSV (UTF-8 or GB18030, up to 16 MiB) or select a built-in dataset. Select input features and one target, then configure the split, hidden layers, activation, and training settings together. The training queue runs one model at a time. You can return to **Models** while it runs.

Runs, checkpoints, and training records are stored in `runs/workbench.sqlite3`. **Pause** saves progress at an epoch boundary; **Resume** continues with the saved weights, optimizer, and shuffle state. After an unexpected shutdown, interrupted runs are paused at the last checkpoint, which is saved every 10 epochs during training.

**Evaluation** compares completed MLPs trained on the same data, fields, and split against the training mean, linear regression, KNN, a decision tree, and a random forest. Test predictions are shown in the target column's original units.

| Path | Contents |
| --- | --- |
| `frontend/` | Vue source and build configuration |
| `src/ai_system/` | Local server, training queue, evaluation, and packaged assets |
| `tests/` | Training and workflow tests |
