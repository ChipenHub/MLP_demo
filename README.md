# Regression Workbench

```sh
uv run ai-system
```

Open <http://127.0.0.1:8502>. Training and inference run locally on the CPU.

From **Models**, open **New model**. Upload a numeric regression CSV (UTF-8 or GB18030, up to 16 MiB) or select a built-in dataset. Select input features and one target, then configure the split and algorithm. MLP, KNN, decision trees, random forests, and histogram gradient boosting are available. The queue trains one model at a time, independently of the page.

**Import configuration** loads settings from a JSON file. **Export configuration** is available on the configuration form and in model details. The JSON contains settings, not datasets or weights. Built-in datasets reopen automatically; for an uploaded dataset, select a CSV with the same columns. To run the Python shown below the form, save it beside the CSV of the same name and install the libraries listed in the script. Built-in CSVs can be downloaded from the code section.

Runs, checkpoints, and training records are stored in `runs/workbench.sqlite3`. MLP runs can pause and resume at epoch boundaries; a checkpoint is also saved every 10 epochs. Other algorithms can pause while queued, but their fit cannot be suspended once it starts.

**Evaluation** compares completed runs trained on the same data, fields, and split against two automatic references: the training mean and linear regression. Test predictions are shown in the target column's original units.

| Path | Contents |
| --- | --- |
| `frontend/` | Vue source and build configuration |
| `src/ai_system/` | Local server, training queue, evaluation, and packaged assets |
| `tests/` | Training and workflow tests |
