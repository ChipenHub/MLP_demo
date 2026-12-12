# Regression Workbench

```sh
uv run ai-system
```

Open <http://127.0.0.1:8502>. MLP training offers **Auto**, **CUDA**, **MPS**, and **CPU**. Auto selects CUDA when available, then MPS, then CPU. The server detects devices on its own machine. On Apple silicon, start the platform with the standard command above and select MPS when available. The standard Windows/Linux environment includes CPU PyTorch. Classical models and interactive predictions use the CPU.

For NVIDIA training, keep a separate CUDA environment. These PowerShell commands use the project dependencies and a CUDA 12.8 build of PyTorch 2.8.0:

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"
uv sync --locked --no-install-package torch
uv pip install --python .venv-cuda/Scripts/python.exe "torch==2.8.0+cu128" --index-url https://download.pytorch.org/whl/cu128
Remove-Item Env:UV_PROJECT_ENVIRONMENT
.\.venv-cuda\Scripts\ai-system.exe
```

On Linux use `UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --locked --no-install-package torch`, install the same torch build with `--python .venv-cuda/bin/python`, and launch `.venv-cuda/bin/ai-system`. Start only one server on port 8502. Model details show the requested and actual training device. Saved weights and checkpoints are stored on CPU for portability.

From **Models**, open **New model**. Upload a CSV (UTF-8 or GB18030, up to 16 MiB) or select a built-in dataset. Choose **Regression** or **Classification**, select numeric input features and one target, then configure the split. Regression supports MLP, KNN, decision trees, random forests, and histogram gradient boosting. The queue trains one model at a time, independently of the page.

Select **Iris classification** to load the bundled [iris.csv](src/ai_system/datasets/iris.csv) with **Classification** and `species` preselected. All four built-ins enter the same editable workflow as uploading their CSV. The MLP accepts text or numeric class labels. Each class needs at least three valid rows, and each partition needs enough room for every class. Review the class counts before training. After training, compare accuracy and macro F1 against the training majority baseline, inspect the confusion matrix, or enter measurements to get a class and its probabilities.

MLP settings include optional **Dropout**, **Early stopping patience**, and **LR plateau patience**. Leave them blank to keep the original training behavior. Early stopping still delivers the epoch with the lowest validation loss; the details page shows actual epochs and the learning rate used each epoch.

**Hyperparameter search** runs the grid of candidate training seeds, learning rates, and dropout probabilities (at most 24 trials). A blank candidate field uses its base setting. Training seeds do not change the data split. Open the triangle beside a model in **Models** to see trial progress and the winner by validation loss. Only the winner is scored on the original test set.

**Cross-validation folds** optionally evaluates a configuration on 2–10 folds of the training and validation rows. An MLP gets a separate inner validation split to choose its epoch. The original test rows are never used for CV. When combined with search, CV runs on the selected configuration and is not nested CV; treat the original test score as the separate final check.

**Import configuration** loads settings from a JSON file. **Export configuration** is available on the configuration form and in model details. The JSON contains settings, not datasets or weights. Built-in datasets reopen automatically; for an uploaded dataset, select a CSV with the same columns. For a single fit without CV, save the generated Python beside the CSV of the same name and install the listed libraries. Search and CV use the workbench queue; export their JSON to run them again in the workbench.

Runs, checkpoints, and training records are stored in `runs/workbench.sqlite3`. MLP runs can pause and resume at epoch boundaries; a checkpoint is also saved every 10 epochs. Completed trials and folds are reused on resume. Other algorithms can pause while queued, but their fit cannot be suspended once it starts.

For regression, **Evaluation** compares completed runs trained on the same data, fields, and split against the training mean and linear regression. Predictions and errors use the target column's original units. The page includes residuals, absolute-error percentiles, and error by feature range; classification shows per-class scores and a confidence calibration table.

To rebuild the Vue frontend after editing it, run `npm ci` and `npm run build` in `frontend/`. Vite writes the assets directly to `src/ai_system/static/`; no copy step is needed.

| Path | Contents |
| --- | --- |
| `frontend/` | Vue source and build configuration |
| `src/ai_system/` | Local server, training queue, evaluation, and packaged assets |
| `tests/` | Training and workflow tests |
