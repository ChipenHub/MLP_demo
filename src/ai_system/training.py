from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import perf_counter

import torch
from torch import nn

BATCH_SIZE = 32
CPU = torch.device("cpu")
_INIT_LOCK = Lock()


@dataclass(frozen=True)
class Split:
    train_pct: int
    val_pct: int
    seed: int
    ids: tuple

    @property
    def counts(self):
        return tuple(map(len, self.ids))

    @classmethod
    def create(cls, count, train_pct, val_pct, seed):
        if train_pct + val_pct >= 100:
            raise ValueError("Reserve at least 1% for the test set.")
        generator = torch.Generator(device=CPU).manual_seed(seed)
        indices = torch.randperm(count, generator=generator, device=CPU)
        ids = indices.tensor_split([count * train_pct // 100, count * (train_pct + val_pct) // 100])
        if any(len(part) == 0 for part in ids):
            raise ValueError("Each split must contain at least one row.")
        return cls(train_pct, val_pct, seed, ids)


def parameter_count(widths):
    return sum((inputs + 1) * outputs for inputs, outputs in zip(widths, widths[1:]))


def build_model(widths, device=CPU):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs, device=device))
        if index < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def predict(model, state, raw):
    model.eval()
    with torch.no_grad():
        result = model((raw - state["x_mean"]) / state["x_scale"])
        return result * state["y_scale"] + state["y_mean"]


def fit(data, split, widths, epochs, lr, progress):
    started = perf_counter()
    values = torch.as_tensor(data.values, dtype=torch.float32, device=CPU)
    raw, target = values[:, :-1], values[:, -1:]
    train_ids, val_ids, test_ids = split.ids
    x_mean = raw[train_ids].mean(0)
    x_scale = raw[train_ids].std(0, unbiased=False)
    x_scale[x_scale < 1e-8] = 1
    y_mean = target[train_ids].mean(0)
    y_scale = target[train_ids].std(0, unbiased=False).clamp_min(1e-8)
    x, y = (raw - x_mean) / x_scale, (target - y_mean) / y_scale
    state = dict(widths=list(widths), x_mean=x_mean, x_scale=x_scale, y_mean=y_mean, y_scale=y_scale)
    generator = torch.Generator(device=CPU)
    with _INIT_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(split.seed)
        model = build_model(widths)
        generator.set_state(torch.random.get_rng_state())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=generator, device=CPU)
        for ids in train_ids[order].split(BATCH_SIZE):
            optimizer.zero_grad()
            mse(model(x[ids]), y[ids]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = mse(model(x[train_ids]), y[train_ids]).item()
            val_loss = mse(model(x[val_ids]), y[val_ids]).item()
        if not (isfinite(train_loss) and isfinite(val_loss)):
            raise ValueError("Loss is not finite. Check the data or use a smaller learning rate.")
        if val_loss < best:
            best = val_loss
            state.update(epoch=epoch, weights={k: v.clone() for k, v in model.state_dict().items()})
        progress((epoch, train_loss, val_loss))
    model.load_state_dict(state["weights"])
    truth = target[test_ids].double()
    prediction = predict(model, state, raw[test_ids]).double()
    if not prediction.isfinite().all():
        raise ValueError("Test predictions are not finite.")
    config = {
        "Dataset": data.source.name, "Features": data.features, "Target": data.target,
        "Split (%)": [split.train_pct, split.val_pct, 100 - split.train_pct - split.val_pct],
        "Rows per split": list(split.counts), "Random seed": split.seed,
        "Layer widths": list(widths), "Activation": "ReLU", "Optimizer": "Adam",
        "Batch size": BATCH_SIZE, "Learning rate": lr, "Epochs": epochs, "Best epoch": state["epoch"],
    }
    return dict(state=state, config=config, seconds=perf_counter() - started,
                mae=(truth - prediction).abs().mean().item())


def infer(record, values):
    state = record["state"]
    # Populate the model directly from the CPU weights without random initialization.
    model = build_model(state["widths"], device="meta")
    model.load_state_dict(state["weights"], assign=True)
    raw = torch.as_tensor(values, dtype=torch.float32, device=CPU)
    return predict(model, state, raw).flatten().numpy()
