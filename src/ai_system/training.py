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
    dropout: float = 0.0
    patience: int = 0
    min_delta: float = 0.0
    lr_patience: int = 0
    lr_factor: float = 0.5
    cv_folds: int = 0
    search_seeds: list[int] = field(default_factory=list)
    search_rates: list[float] = field(default_factory=list)
    search_dropouts: list[float] = field(default_factory=list)
    fit_seed: int | None = None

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


class RunDropout(nn.Module):
    def __init__(self, probability, generator):
        super().__init__()
        self.probability = probability
        self.generator = generator

    def forward(self, values):
        if not self.training:
            return values
        # A private CPU RNG gives every backend the same resumable mask stream.
        keep = torch.rand(values.shape, generator=self.generator, device=CPU) >= self.probability
        return values * keep.to(values.device) / (1 - self.probability)


def build_model(widths, activation, device=CPU, dropout=0.0, generator=None):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(inputs, outputs, device=device))
        if index < len(widths) - 2:
            layers.append(ACTIVATIONS[activation]())
            if dropout:
                layers.append(RunDropout(dropout, generator))
    return nn.Sequential(*layers)


def predict(model, state, raw):
    model.eval()
    with torch.no_grad():
        result = model((raw - state["x_mean"]) / state["x_scale"])
        if state.get("classes"):
            return result.softmax(dim=1)
        return result * state["y_scale"] + state["y_mean"]


def fit(data, config, progress, checkpoint=None, device=None, *, split=None, evaluate_test=True):

    # config the parameters
    device = resolve_device(config.device) if device is None else device
    started = perf_counter()
    split = config.split(data) if split is None else split
    fit_seed = split.seed if config.fit_seed is None else config.fit_seed
    classes = list(data.classes) if config.task == "classification" else []
    widths = [len(data.features), *config.hidden, len(classes) or 1]
    values = torch.as_tensor(data.values, dtype=torch.float32, device=CPU)

    # prepare the data
    raw, target = values[:, :-1], values[:, -1:]
    train_ids, val_ids, test_ids = split.ids
    x_mean = raw[train_ids].mean(0)
    x_scale = raw[train_ids].std(0, unbiased=False)
    x_scale[x_scale < 1e-8] = 1
    y_mean = target[train_ids].mean(0)
    y_scale = target[train_ids].std(0, unbiased=False).clamp_min(1e-8)

    # x, y is the data after scaled shrink
    x, y = (raw - x_mean) / x_scale, (target - y_mean) / y_scale
    state = dict(widths=widths, activation=config.activation, x_mean=x_mean, x_scale=x_scale,
                 y_mean=y_mean, y_scale=y_scale, dropout=config.dropout)
    if classes:
        y = target.flatten().long()
        state["classes"] = classes
    generator = torch.Generator(device=CPU)
    dropout_rng = torch.Generator(device=CPU).manual_seed(fit_seed + 2**32)
    with _INIT_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(fit_seed)

        #create the net
        model = build_model(widths, config.activation, dropout=config.dropout, generator=dropout_rng)
        generator.set_state(torch.random.get_rng_state())
    model.to(device)
    x, y = x.to(device), y.to(device)
    train_device, val_device = train_ids.to(device), val_ids.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.rate)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=config.lr_factor, patience=config.lr_patience,
        threshold=config.min_delta, threshold_mode="abs") if config.lr_patience else None)
    loss_fn = nn.CrossEntropyLoss() if classes else nn.MSELoss()
    history, best, elapsed = [], float("inf"), 0.0
    significant_best, stale = float("inf"), 0

    # **important**
    # recover from the checkpoint: perfectly recovered
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["rng"])
        if "dropout_rng" in checkpoint:
            dropout_rng.set_state(checkpoint["dropout_rng"])
        if scheduler and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        state.update(checkpoint["best"])
        history, elapsed = checkpoint["history"], checkpoint["seconds"]
        best = history[state["epoch"] - 1][2]
        significant_best, stale = checkpoint.get("early_stop", (best, 0))

    # define the way to storage the practice state
    def snapshot():
        return dict(model=cpu_snapshot(model.state_dict()), optimizer=cpu_snapshot(optimizer.state_dict()), rng=generator.get_state(),
                    best=dict(epoch=state["epoch"], weights=state["weights"]), history=history,
                    dropout_rng=dropout_rng.get_state(), early_stop=(significant_best, stale),
                    **({"scheduler": scheduler.state_dict()} if scheduler else {}),
                    seconds=elapsed + perf_counter() - started)

    # start training
    for epoch in range(len(history) + 1, config.epochs + 1):
        if config.patience and stale >= config.patience:
            break
        learning_rate = optimizer.param_groups[0]["lr"]

        # switch to train mode
        model.train()
        order = torch.randperm(len(train_ids), generator=generator, device=CPU)

        # make a param updating after a batch finished
        for ids in train_device[order.to(device)].split(BATCH_SIZE):

            optimizer.zero_grad()
            loss_fn(model(x[ids]), y[ids]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(x[train_device]), y[train_device]).item()
            val_loss = loss_fn(model(x[val_device]), y[val_device]).item()
        if not (isfinite(train_loss) and isfinite(val_loss)):
            raise ValueError("Loss is not finite. Check the data or use a smaller learning rate.")
        if val_loss < best:
            best = val_loss
            state.update(epoch=epoch, weights=cpu_snapshot(model.state_dict()))
        if val_loss < significant_best - config.min_delta:
            significant_best, stale = val_loss, 0
        else:
            stale += 1
        if scheduler:
            scheduler.step(val_loss)
        history.append((epoch, train_loss, val_loss, learning_rate))
        progress(history, snapshot)
    mae = None
    if evaluate_test:
        model.to(CPU)
        model.load_state_dict(state["weights"])
        truth = target[test_ids].double()
        prediction = predict(model, state, raw[test_ids]).double()
        if not prediction.isfinite().all():
            raise ValueError("Test predictions are not finite.")
        if not classes:
            mae = (truth - prediction).abs().mean().item()
    return dict(device=device.type, state=state, history=history, seconds=elapsed + perf_counter() - started,
                mae=mae, validation_loss=best)


def infer(record, values):
    state = record["state"]
    # Populate the model directly from the CPU weights without random initialization.
    model = build_model(state["widths"], state["activation"], device="meta", dropout=state.get("dropout", 0.0))
    model.load_state_dict(state["weights"], assign=True)
    raw = torch.as_tensor(values, dtype=torch.float32, device=CPU)
    output = predict(model, state, raw).numpy()
    return output if state.get("classes") else output.flatten()
