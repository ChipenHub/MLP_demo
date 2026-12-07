import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_DIR = Path(__file__).with_name("datasets")
BUILT_INS = {
    "housing": ("Housing prices", "housing.csv", "price_wan"),
    "diabetes": ("Diabetes progression", "diabetes_progression.csv", "progression_1y"),
    "friedman": ("Friedman nonlinear regression", "friedman.csv", "response"),
}


def built_in(key):
    _, filename, target = BUILT_INS[key]
    path = DATASET_DIR / filename
    return Source.read(filename, path.read_bytes()), target


def read_table(blob):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            table = pd.read_csv(BytesIO(blob), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except (ValueError, TypeError):
            raise ValueError("Invalid CSV file.") from None
        if len(table.columns) < 2:
            raise ValueError("At least two columns are required.")
        return table
    raise ValueError("CSV encoding must be UTF-8 or GB18030.")


def numeric_rows(table, target, features):
    numeric = table[[*features, target]].apply(pd.to_numeric, errors="coerce")
    with np.errstate(over="ignore", invalid="ignore"):
        values = numeric.to_numpy(dtype=np.float32)
    valid = np.isfinite(values).all(axis=1)
    return values[valid], np.flatnonzero(valid) + 1


@dataclass
class Source:
    name: str
    digest: str
    table: pd.DataFrame

    @classmethod
    def read(cls, name, blob):
        return cls(name, hashlib.sha256(blob).hexdigest(), read_table(blob))


@dataclass
class Dataset:
    name: str
    digest: str
    total: int
    target: str
    features: list[str]
    values: np.ndarray
    rows: np.ndarray

    @property
    def dropped(self):
        return self.total - len(self.rows)

    @property
    def signature(self):
        return self.digest, self.target, tuple(self.features)

    @classmethod
    def select(cls, source, target, features):
        columns = source.table.columns
        if target not in columns or target in features or not set(features).issubset(columns):
            raise ValueError("Select a target and distinct input columns.")
        features = list(dict.fromkeys(features))
        values, rows = numeric_rows(source.table, target, features)
        return cls(source.name, source.digest, len(source.table), target, features, values, rows)

    def scope(self, split):
        digest = hashlib.sha256(json.dumps([self.signature, split.seed]).encode())
        for part in split.ids:
            digest.update(b"|")
            digest.update(part.numpy().tobytes())
        return digest.hexdigest()
