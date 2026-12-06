"""Local CPU training and standalone inference for the housing example."""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "housing.csv"
OUT = ROOT / "runs" / "housing"
FEATURES = ["area_m2", "age_years", "rooms", "metro_km"]
TARGET = "price_wan"
SEED = 42


def write_rows(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def prepare_data():
    if not DATA.exists():
        rng = np.random.default_rng(SEED)
        area = rng.uniform(45, 160, 500)
        age = rng.integers(0, 31, 500)
        rooms = rng.integers(1, 6, 500)
        metro = rng.uniform(0.1, 5, 500)
        price = 75 + 2.6 * area - 1.8 * age + 8 * rooms - 7 * metro
        price += rng.normal(0, 9, 500)
        write_rows(DATA, FEATURES + [TARGET],
                   np.column_stack((area, age, rooms, metro, price)).round(4))
    data = np.genfromtxt(DATA, delimiter=",", names=True, encoding="utf-8")
    x = np.column_stack([data[key] for key in FEATURES])
    y = np.asarray(data[TARGET]).reshape(-1, 1)
    if len(y) < 10 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected at least 10 rows of finite numeric data.")
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def build_model(widths):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs))
        if index < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def predict(model, state, raw):
    model.eval()
    with torch.no_grad():
        result = model((raw - state["x_mean"]) / state["x_scale"])
        return result * state["y_scale"] + state["y_mean"]


def split_rows(count, train_pct, val_pct, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(count, generator=generator)
    return indices.tensor_split([count * train_pct // 100, count * (train_pct + val_pct) // 100])


def fit(raw, price, split, features, widths, epochs, lr, on_epoch=None):
    train_ids, val_ids, test_ids = split
    state = dict(widths=widths, features=features,
                 x_mean=raw[train_ids].mean(0), x_scale=raw[train_ids].std(0, unbiased=False))
    state["x_scale"][state["x_scale"] < 1e-8] = 1
    x = (raw - state["x_mean"]) / state["x_scale"]
    state.update(y_mean=price[train_ids].mean(0), y_scale=price[train_ids].std(0, unbiased=False).clamp_min(1e-8))
    y = (price - state["y_mean"]) / state["y_scale"]
    model = build_model(widths)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in train_ids[torch.randperm(len(train_ids))].split(32):
            optimizer.zero_grad()
            loss = loss_fn(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(x[train_ids]), y[train_ids]).item()
            val_loss = loss_fn(model(x[val_ids]), y[val_ids]).item()
        history.append((epoch, train_loss, val_loss))
        if not np.isfinite(train_loss + val_loss):
            raise ValueError("训练损失超出数值范围，请检查数据或降低学习率。")
        if val_loss < best:
            best = val_loss
            state.update(weights=copy.deepcopy(model.state_dict()), epoch=epoch)
        if on_epoch is not None:
            on_epoch(history)

    model.load_state_dict(state["weights"])
    predicted = predict(model, state, raw[test_ids])
    return model, state, history, predicted


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    raw, price = prepare_data()
    # Preserve the original CLI random sequence for reproducible historical runs.
    indices = torch.randperm(len(raw))
    split = indices.tensor_split([int(.70 * len(raw)), int(.85 * len(raw))])
    train_ids, val_ids, test_ids = split
    model, state, history, predicted = fit(raw, price, split, FEATURES, [len(FEATURES), 32, 16, 1], 150, .001)
    best = history[state["epoch"] - 1][2]
    write_rows(OUT / "history.csv", ["epoch", "train_mse", "val_mse"], history)
    torch.save(state, OUT / "model.pt")
    write_rows(OUT / "test_predictions.csv", ["data_index", "actual_wan", "predicted_wan"],
               zip(test_ids.tolist(), price[test_ids].flatten().tolist(), predicted.flatten().tolist()))
    example = predict(model, state, torch.tensor([[115., 6., 3., .5]])).item()
    metrics = dict(split_sizes=[len(train_ids), len(val_ids), len(test_ids)],
                   best_epoch=state["epoch"], best_val_mse=best,
                   mae_wan=(predicted - price[test_ids]).abs().mean().item(),
                   baseline_mae_wan=(state["y_mean"] - price[test_ids]).abs().mean().item(),
                   example_wan=example)
    summary = json.dumps(metrics, indent=2)
    (OUT / "metrics.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", nargs=4, type=float, metavar=tuple(FEATURES))
    args = parser.parse_args()
    if args.predict is None:
        train()
    else:
        checkpoint = torch.load(OUT / "model.pt", map_location="cpu", weights_only=True)
        network = build_model(checkpoint["widths"])
        network.load_state_dict(checkpoint["weights"])
        value = predict(network, checkpoint, torch.tensor([args.predict])).item()
        print(f"price_wan={value:.8f}")
