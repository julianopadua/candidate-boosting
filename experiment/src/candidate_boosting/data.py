"""Canonical UCI acquisition and fold-local preprocessing."""
from io import BytesIO, StringIO
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer

SOURCES = {
    "wisconsin": (17, "breast+cancer+wisconsin+diagnostic", "10.24432/C5DW2B", 569),
    "adult": (2, "adult", "10.24432/C5XW20", 48842),
    "wine": (186, "wine+quality", "10.24432/C56S3T", 4898),
}
ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
                 "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
                 "hours-per-week", "native-country", "income"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def duplicate_groups(X):
    # Predictor-only identity; no target or learned preprocessing participates.
    return pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)


def load_dataset(name, root):
    root = Path(root)
    cache = root / "data" / name
    cache.mkdir(parents=True, exist_ok=True)
    ident, slug, doi, expected = SOURCES[name]
    url = f"https://archive.ics.uci.edu/static/public/{ident}/{slug}.zip"
    archive = cache / "source.zip"
    if not archive.exists():
        response = httpx.get(url, follow_redirects=True, timeout=120.)
        response.raise_for_status()
        temporary = cache / "download.tmp"
        temporary.write_bytes(response.content)
        with ZipFile(temporary) as probe:
            if probe.testzip() is not None:
                raise ValueError("Corrupt UCI archive")
        temporary.replace(archive)
    with ZipFile(archive) as z:
        if name == "wisconsin":
            frame = pd.read_csv(BytesIO(z.read("wdbc.data")), header=None)
            y = (frame[1] == "M").astype(int).to_numpy()
            X = frame.iloc[:, 2:].copy()
            X.columns = [f"feature_{i+1:02}" for i in range(30)]
        elif name == "wine":
            frame = pd.read_csv(BytesIO(z.read("winequality-white.csv")), sep=";")
            y = frame.pop("quality").to_numpy(dtype=float)
            X = frame
        else:
            parts = []
            for filename in ("adult.data", "adult.test"):
                text = z.read(filename).decode()
                text = "\n".join(line for line in text.splitlines() if line.strip() and not line.startswith("|"))
                parts.append(pd.read_csv(StringIO(text), names=ADULT_COLUMNS, skipinitialspace=True, na_values="?"))
            frame = pd.concat(parts, ignore_index=True)
            y = (frame.pop("income").str.strip().str.rstrip(".") == ">50K").astype(int).to_numpy()
            X = frame
    if len(X) != expected or not np.isfinite(y).all():
        raise ValueError(f"Unexpected canonical dataset dimensions/target for {name}")
    groups = duplicate_groups(X)
    group_targets = pd.DataFrame({"group": groups, "target": y}).groupby("group").target.nunique()
    manifest = dict(name=name, source_url=url, canonical_url=f"https://archive.ics.uci.edu/dataset/{ident}/{slug}",
        doi=doi, license="CC BY 4.0", archive_sha256=sha256(archive), rows=len(X), features=X.shape[1],
        feature_dtypes={str(k): str(v) for k,v in X.dtypes.items()},
        missing={str(k): int(v) for k,v in X.isna().sum().items()}, unique_predictor_groups=len(np.unique(groups)),
        conflicting_target_groups=int((group_targets > 1).sum()),
        target_counts={str(k): int(v) for k,v in pd.Series(y).value_counts().sort_index().items()},
        target="malignant=1" if name=="wisconsin" else "income>50K=1; pooled official partitions; fnlwgt is a predictor" if name=="adult" else "original white-wine quality score")
    manifest_path = cache / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Cached dataset no longer matches its acquisition manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    return X, y, groups, manifest


def as_float32(X):
    return np.asarray(X, dtype=np.float32)


def preprocessing(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), categorical))
    return Pipeline([("columns", ColumnTransformer(transformers, sparse_threshold=0.)),
                     ("float32", FunctionTransformer(as_float32))])


def make_splits(X, y, groups, classification, folds, seed):
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed) if classification else GroupKFold(folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(X, y, groups))
    for train, test in splits:
        if np.intersect1d(groups[train], groups[test]).size:
            raise AssertionError("Predictor duplicate group crosses a fold")
        if classification and (len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2):
            raise ValueError("A classification fold lacks one class")
    return splits
