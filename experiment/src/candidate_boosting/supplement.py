"""Contextual LightGBM and time-matched native fits. Does not rewrite the frozen pilot."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import xgboost as xgb
from scipy.special import expit

from .data import preprocessing
from .native import WallClockStop
from .study import BUILD, atomic_json, data_for, digest, estimator, metrics


def _load_parent(parent):
    parent = Path(parent)
    manifest = json.loads((parent / "manifest.json").read_text())
    status = json.loads((parent / "status.json").read_text())
    if status.get("state") != "complete":
        raise ValueError("Supplementary fits require a completed parent run")
    splits = json.loads((parent / "splits.json").read_text())
    if digest(splits) != manifest["split_sha256"]:
        raise ValueError("Parent splits no longer match the frozen hash")
    return parent, manifest, splits


def _predict(model, matrix, classification):
    margin = model.get_booster().predict(matrix, output_margin=True)
    prediction = expit(margin) if classification else margin
    return margin, prediction


def _write_result(path, payload, arrays):
    prediction_path = path.with_suffix(".npz")
    temporary = prediction_path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(prediction_path)
    from .data import sha256
    payload["prediction_sha256"] = sha256(prediction_path)
    atomic_json(path, payload)
    return payload


def fit_matched_native(X, y, train, test, classification, config, base, seed, target_seconds, max_rounds):
    pre = preprocessing(X)
    transformed_train = np.asarray(pre.fit_transform(X.iloc[train]), dtype=np.float32)
    transformed_test = np.asarray(pre.transform(X.iloc[test]), dtype=np.float32)
    model = estimator("A", classification, config, base, seed, rounds=max_rounds)
    started = time.perf_counter()
    model.fit(transformed_train, y[train], callbacks=[WallClockStop(started + target_seconds)])
    fit_seconds = time.perf_counter() - started
    retained = int(model.get_booster().num_boosted_rounds())
    test_matrix = xgb.DMatrix(transformed_test, nthread=config["n_jobs"])
    train_matrix = xgb.DMatrix(transformed_train, nthread=config["n_jobs"])
    test_margin, test_prediction = _predict(model, test_matrix, classification)
    train_margin, train_prediction = _predict(model, train_matrix, classification)
    stop = "time_match" if retained < max_rounds else "round_cap"
    return dict(
        kind="matched-A", fit_seconds=fit_seconds, retained_trees=retained, stop_reason=stop,
        metrics=metrics(y[test], test_prediction, classification, test_margin if classification else None),
        training_metrics=metrics(y[train], train_prediction, classification, train_margin if classification else None),
        prediction=test_prediction, target=y[test], test_indices=np.asarray(test),
    )


def fit_lightgbm(X, y, train, test, classification, config, base, seed, rounds):
    import lightgbm as lgb
    pre = preprocessing(X)
    transformed_train = np.asarray(pre.fit_transform(X.iloc[train]), dtype=np.float32)
    transformed_test = np.asarray(pre.transform(X.iloc[test]), dtype=np.float32)
    common = dict(
        n_estimators=rounds, learning_rate=base["learning_rate"], max_depth=base["max_depth"],
        num_leaves=2 ** int(base["max_depth"]), min_child_weight=base["min_child_weight"],
        reg_lambda=base["reg_lambda"], colsample_bytree=config["colsample_bytree"],
        data_sample_strategy="goss", n_jobs=config["n_jobs"], random_state=seed, verbose=-1,
    )
    if classification:
        model = lgb.LGBMClassifier(objective="binary", **common)
    else:
        model = lgb.LGBMRegressor(objective="regression", **common)
    started = time.perf_counter()
    model.fit(transformed_train, y[train])
    fit_seconds = time.perf_counter() - started
    if classification:
        test_prediction = model.predict_proba(transformed_test)[:, 1]
        train_prediction = model.predict_proba(transformed_train)[:, 1]
        # LightGBM raw scores are not the pilot's mean-margin logistic loss argument.
        test_metrics = metrics(y[test], test_prediction, True, margin=None)
        train_metrics = metrics(y[train], train_prediction, True, margin=None)
    else:
        test_prediction = model.predict(transformed_test)
        train_prediction = model.predict(transformed_train)
        test_metrics = metrics(y[test], test_prediction, False)
        train_metrics = metrics(y[train], train_prediction, False)
    retained = int(model.booster_.num_trees())
    return dict(
        kind="LGBM", fit_seconds=fit_seconds, retained_trees=retained, stop_reason="round_budget",
        metrics=test_metrics, training_metrics=train_metrics, prediction=np.asarray(test_prediction, dtype=float),
        target=y[test], test_indices=np.asarray(test), num_leaves=common["num_leaves"],
    )


def run_supplement(parent, run, max_rounds=20000, lightgbm_rounds=200):
    parent, manifest, splits = _load_parent(parent)
    config = manifest["config"]
    run = Path(run)
    if run.resolve() == parent.resolve():
        raise ValueError("The supplement must use a new run directory")
    run.mkdir(parents=True, exist_ok=True)
    record = dict(
        created_at=datetime.now(timezone.utc).isoformat(), role="supplement",
        parent=str(parent), parent_split_sha256=manifest["split_sha256"],
        max_rounds=max_rounds, lightgbm_rounds=lightgbm_rounds,
        dart_matched="not_run",
        dart_reason=("Pilot DART fit time already exceeds selected C on Wisconsin and Adult, "
                     "so extra DART rounds are not a cheap matched-compute control."),
        lightgbm_mapping=("Depth, learning rate, min_child_weight, L2 and column subsample follow the "
                          "outer-fold native configuration. num_leaves is 2^depth. GOSS uses LightGBM defaults "
                          "for its gradient sample rates and does not reuse the XGBoost row subsample. "
                          "The initial score is LightGBM's, not the pilot mean margin."),
    )
    atomic_json(run / "manifest.json", record)
    for name in config["datasets"]:
        X, y, _, _ = data_for(config, name)
        classification = name != "wine"
        for fold, split in enumerate(splits[name]):
            train = np.asarray(split["train"])
            test = np.asarray(split["test"])
            selected = json.loads((parent / name / f"fold-{fold}" / "selected.json").read_text())
            base = selected["base"]
            for seed in config["final_seeds"][name]:
                reference = json.loads((parent / name / f"fold-{fold}" / f"{selected['C']}-s{seed}.json").read_text())
                folder = run / name / f"fold-{fold}"
                folder.mkdir(parents=True, exist_ok=True)
                matched_path = folder / f"matched-A-s{seed}.json"
                if not matched_path.exists():
                    fitted = fit_matched_native(X, y, train, test, classification, config, base, seed,
                                                reference["fit_seconds"], max_rounds)
                    print(f"{name} fold {fold} matched-A s{seed}: {fitted['fit_seconds']:.2f}s "
                          f"target={reference['fit_seconds']:.2f}s trees={fitted['retained_trees']}", flush=True)
                    _write_result(matched_path, {k: v for k, v in fitted.items() if k not in ("prediction", "target", "test_indices")} | dict(
                        seed=seed, base=base, reference_fit_seconds=reference["fit_seconds"],
                        reference_primary=reference["metrics"]["log_loss" if classification else "rmse"],
                        reference_label=selected["C"], train_rows=int(len(train)), test_rows=int(len(test)),
                    ), dict(test_indices=fitted["test_indices"], target=fitted["target"], prediction=fitted["prediction"]))
                lgbm_path = folder / f"LGBM-s{seed}.json"
                if not lgbm_path.exists():
                    fitted = fit_lightgbm(X, y, train, test, classification, config, base, seed, lightgbm_rounds)
                    print(f"{name} fold {fold} LGBM s{seed}: {fitted['fit_seconds']:.2f}s "
                          f"primary={fitted['metrics']['log_loss' if classification else 'rmse']:.6f}", flush=True)
                    _write_result(lgbm_path, {k: v for k, v in fitted.items() if k not in ("prediction", "target", "test_indices")} | dict(
                        seed=seed, base=base, reference_primary=reference["metrics"]["log_loss" if classification else "rmse"],
                        reference_label=selected["C"], train_rows=int(len(train)), test_rows=int(len(test)),
                        requested_rounds=lightgbm_rounds,
                    ), dict(test_indices=fitted["test_indices"], target=fitted["target"], prediction=fitted["prediction"]))
    atomic_json(run / "status.json", {"state": "complete", "finished_at": datetime.now(timezone.utc).isoformat()})
    return run


def main_parent():
    return BUILD / "pilot-01"
