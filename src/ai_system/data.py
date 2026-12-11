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
    "iris": ("Iris classification", "iris.csv", "species"),
}


def built_in(key):
    _, filename, target = BUILT_INS[key]
    path = DATASET_DIR / filename
    return Source.read(filename, path.read_bytes()), target


def read_table(blob, label=None):
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            options = {"dtype": {label: str}, "keep_default_na": False} if label is not None else {}
            table = pd.read_csv(BytesIO(blob), encoding=encoding, **options)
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


def classified_rows(table, target, features):
    labels = table[target].astype("string").fillna("").str.strip()
    x = table[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    valid = np.isfinite(x).all(axis=1) & labels.ne("").to_numpy(dtype=bool)
    classes, codes, counts = np.unique(labels[valid].to_numpy(dtype=str), return_inverse=True, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Classification requires at least two distinct labels among valid rows.")
    rare = classes[counts < 3]
    if len(rare):
        raise ValueError("Each class needs at least three valid rows. Too few: " + ", ".join(rare[:10]))
    return np.column_stack([x[valid], codes]).astype(np.float32), np.flatnonzero(valid)+1, classes.tolist()


@dataclass
class Source:
    name: str
    digest: str
    table: pd.DataFrame
    blob: bytes

    @classmethod
    def read(cls, name, blob):
        return cls(name, hashlib.sha256(blob).hexdigest(), read_table(blob), blob)


@dataclass
class Dataset:
    name: str
    digest: str
    total: int
    target: str
    features: list[str]
    values: np.ndarray
    rows: np.ndarray
    classes: tuple = ()

    @property
    def dropped(self):
        return self.total - len(self.rows)

    @property
    def signature(self):
        return self.digest, self.target, tuple(self.features)

    @classmethod
    def select(cls, source, target, features, task='regression'):
        columns = source.table.columns
        if target not in columns or target in features or not set(features).issubset(columns):
            raise ValueError("Select a target and distinct input columns.")
        features = list(dict.fromkeys(features))
        if task == 'classification':
            values, rows, classes = classified_rows(read_table(source.blob,target),target,features)
            return cls(source.name,source.digest,len(source.table),target,features,values,rows,tuple(classes))
        values, rows = numeric_rows(source.table, target, features)
        return cls(source.name, source.digest, len(source.table), target, features, values, rows)

    def scope(self, split):
        digest = hashlib.sha256(json.dumps([self.signature, split.seed]).encode())
        if self.classes:
            digest.update(json.dumps(self.classes).encode())
        for part in split.ids:
            digest.update(b"|")
            digest.update(part.numpy().tobytes())
        return digest.hexdigest()
