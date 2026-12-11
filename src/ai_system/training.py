from dataclasses import dataclass, field
from math import isfinite
from threading import Lock
from time import perf_counter

import torch
from torch import nn

BATCH_SIZE = 32
CPU = torch.device("cpu")
_INIT_LOCK = Lock()
ACTIVATIONS = {"ReLU": nn.ReLU, "Leaky ReLU": nn.LeakyReLU, "Tanh": nn.Tanh,
               "Sigmoid": nn.Sigmoid, "GELU": nn.GELU}


def available_devices():
    return {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}


def resolve_device(requested):
    if requested == "cpu":
        return CPU
    available = available_devices()
    if requested == "auto":
        return torch.device(next(name for name, supported in available.items() if supported))
    if not available.get(requested):
        raise ValueError(f"Training device {requested} is unavailable in this PyTorch environment.")
    return torch.device(requested)


def cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    return value


@dataclass(frozen=True)
class RunConfig:
    train: int
    validation: int
    seed: int
    hidden: list[int]
    activation: str
    epochs: int
    rate: float
    algorithm: str = "mlp"
    params: dict = field(default_factory=dict)

    task: str = 'regression'
    device: str = 'cpu'

    def split(self, data):
        if self.task == 'classification':
            return Split.stratified(data.values[:, -1], self.train, self.validation, self.seed)
        return Split.create(len(data.rows), self.train, self.validation, self.seed)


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
    def stratified(cls, labels, train_pct, val_pct, seed):
        labels = torch.as_tensor(labels, dtype=torch.long)
        counts = labels.bincount()
        n = len(labels)
        train = n * train_pct // 100
        end = n * (train_pct + val_pct) // 100
        if min(train, end-train, n-end) < len(counts) or counts.min().item() < 3:
            raise ValueError("Each partition needs space for every class. Adjust the split percentages.")
        def allocate(sizes, total, reserve):
            ideal = sizes.double() * total / sizes.sum()
            shares = ideal.floor().long().clamp(min=1).minimum(sizes-reserve)
            while shares.sum() != total:
                delta = total-int(shares.sum())
                eligible = shares < sizes-reserve if delta > 0 else shares > 1
                residual = ideal-shares if delta > 0 else shares-ideal
                k = min(abs(delta), int(eligible.sum()))
                indices = residual.masked_fill(~eligible, -float("inf")).topk(k).indices
                shares[indices] += 1 if delta > 0 else -1
            return shares
        tr = allocate(counts, train, 2)
        va = allocate(counts-tr, end-train, 1)
        gen = torch.Generator().manual_seed(seed)
        parts = [[],[],[]]
        for label in range(len(counts)):
            ids = torch.where(labels == label)[0]
            ids = ids[torch.randperm(len(ids), generator=gen)]
            for dst, chunk in zip(parts, ids.tensor_split([int(tr[label]),int(tr[label]+va[label])])):
                dst.append(chunk)
        return cls(train_pct,val_pct,seed,tuple(torch.cat(p) for p in parts))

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


def build_model(widths, activation, device=CPU):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs, device=device))
        if index < len(widths) - 2:
            layers.append(ACTIVATIONS[activation]())
    return nn.Sequential(*layers)


def predict(model, state, raw):
    model.eval()
    with torch.no_grad():
        result = model((raw - state["x_mean"]) / state["x_scale"])
        if state.get("classes"):
            return result.softmax(dim=1)
        return result * state["y_scale"] + state["y_mean"]


def fit(data, config, progress, checkpoint=None, device=None):
    device = resolve_device(config.device) if device is None else device
    started = perf_counter()
    split = config.split(data)
    classes = list(data.classes) if config.task == "classification" else []
    widths = [len(data.features), *config.hidden, len(classes) or 1]
    values = torch.as_tensor(data.values, dtype=torch.float32, device=CPU)
    raw, target = values[:, :-1], values[:, -1:]
    train_ids, val_ids, test_ids = split.ids
    x_mean = raw[train_ids].mean(0)
    x_scale = raw[train_ids].std(0, unbiased=False)
    x_scale[x_scale < 1e-8] = 1
    y_mean = target[train_ids].mean(0)
    y_scale = target[train_ids].std(0, unbiased=False).clamp_min(1e-8)
    x, y = (raw - x_mean) / x_scale, (target - y_mean) / y_scale
    state = dict(widths=widths, activation=config.activation, x_mean=x_mean, x_scale=x_scale,
                 y_mean=y_mean, y_scale=y_scale)
    if classes:
        y = target.flatten().long()
        state["classes"] = classes
    generator = torch.Generator(device=CPU)
    with _INIT_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(split.seed)
        model = build_model(widths, config.activation)
        generator.set_state(torch.random.get_rng_state())
    model.to(device)
    x, y = x.to(device), y.to(device)
    train_device, val_device = train_ids.to(device), val_ids.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.rate)
    mse = nn.CrossEntropyLoss() if classes else nn.MSELoss()
    history, best, elapsed = [], float("inf"), 0.0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["rng"])
        state.update(checkpoint["best"])
        history, elapsed = checkpoint["history"], checkpoint["seconds"]
        best = history[state["epoch"] - 1][2]

    def snapshot():
        return dict(model=cpu_snapshot(model.state_dict()), optimizer=cpu_snapshot(optimizer.state_dict()), rng=generator.get_state(),
                    best=dict(epoch=state["epoch"], weights=state["weights"]), history=history,
                    seconds=elapsed + perf_counter() - started)

    for epoch in range(len(history) + 1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=generator, device=CPU)
        for ids in train_device[order.to(device)].split(BATCH_SIZE):
            optimizer.zero_grad()
            mse(model(x[ids]), y[ids]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = mse(model(x[train_device]), y[train_device]).item()
            val_loss = mse(model(x[val_device]), y[val_device]).item()
        if not (isfinite(train_loss) and isfinite(val_loss)):
            raise ValueError("Loss is not finite. Check the data or use a smaller learning rate.")
        if val_loss < best:
            best = val_loss
            state.update(epoch=epoch, weights=cpu_snapshot(model.state_dict()))
        history.append((epoch, train_loss, val_loss))
        progress(history, snapshot)
    model.to(CPU)
    model.load_state_dict(state["weights"])
    truth = target[test_ids].double()
    prediction = predict(model, state, raw[test_ids]).double()
    if not prediction.isfinite().all():
        raise ValueError("Test predictions are not finite.")
    return dict(device=device.type, state=state, history=history, seconds=elapsed + perf_counter() - started,
                mae=None if classes else (truth - prediction).abs().mean().item())


def infer(record, values):
    state = record["state"]
    # Populate the model directly from the CPU weights without random initialization.
    model = build_model(state["widths"], state["activation"], device="meta")
    model.load_state_dict(state["weights"], assign=True)
    raw = torch.as_tensor(values, dtype=torch.float32, device=CPU)
    output = predict(model, state, raw).numpy()
    return output if state.get("classes") else output.flatten()
