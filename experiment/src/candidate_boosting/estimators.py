"""scikit-learn estimators with explicit, training-only candidate selection."""
from collections import deque
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import validate_data, check_is_fitted, check_random_state
from sklearn.utils.multiclass import check_classification_targets
import xgboost as xgb

from .selection import derivatives, loss, redundancy, select


def candidate_seed(seed, round_index, candidate_index):
    return int(np.random.SeedSequence([int(seed), round_index, candidate_index]).generate_state(1)[0])


def continue_once(parent, matrix, params, round_index, seed):
    """Restore a predictive parent, reapply parameters, append one native tree."""
    candidate = xgb.Booster(model_file=parent.save_raw(raw_format="ubj"))
    candidate.set_param({**params, "seed": seed, "seed_per_iteration": False})
    candidate.update(matrix, iteration=round_index)
    if candidate.num_boosted_rounds() != parent.num_boosted_rounds()+1:
        raise RuntimeError("Continuation did not append exactly one round")
    return candidate


def count_leaves(booster):
    def visit(node):
        return 1 if "leaf" in node else sum(visit(c) for c in node["children"])
    return sum(visit(json.loads(t)) for t in booster.get_dump(dump_format="json"))


class _CandidateBase(BaseEstimator):
    def __init__(self, n_estimators=200, learning_rate=0.1, max_depth=3,
                 min_child_weight=1., subsample=0.8, colsample_bytree=0.8,
                 reg_lambda=1., reg_alpha=0., gamma=0., max_bin=256,
                 n_candidates=1, selection="gain", gain_fraction=0.9,
                 history_window=10, redundancy="hessian", random_state=None,
                 n_jobs=4, record_diagnostics=True):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.max_bin = max_bin
        self.n_candidates = n_candidates
        self.selection = selection
        self.gain_fraction = gain_fraction
        self.history_window = history_window
        self.redundancy = redundancy
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.record_diagnostics = record_diagnostics

    def _validate_parameters(self):
        for name in ("n_estimators", "max_depth", "max_bin", "n_candidates", "history_window", "n_jobs"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.gain_fraction <= 1 or not 0 < self.learning_rate <= 1:
            raise ValueError("gain_fraction and learning_rate must belong to (0, 1]")
        if not 0 < self.subsample <= 1 or not 0 < self.colsample_bytree <= 1:
            raise ValueError("Sampling fractions must belong to (0, 1]")
        if self.n_candidates > 1 and self.subsample == self.colsample_bytree == 1:
            raise ValueError("Multiple candidates require stochastic subsampling")
        if self.selection not in ("gain", "diversity") or self.redundancy not in ("hessian", "cosine", "pearson"):
            raise ValueError("Unknown selection or redundancy")
        if min(self.reg_lambda, self.reg_alpha, self.gamma, self.min_child_weight) < 0:
            raise ValueError("Regularization must be nonnegative")

    def fit(self, X, y):
        self._validate_parameters()
        X, y = validate_data(self, X, y, dtype=np.float32, ensure_all_finite=True)
        if self._classification:
            check_classification_targets(y)
            self.classes_, y = np.unique(y, return_inverse=True)
            if len(self.classes_) != 2:
                raise ValueError("Exactly two target classes are required")
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Target must be finite")
        self.seed_ = int(self.random_state) if isinstance(self.random_state, (int, np.integer)) else int(check_random_state(self.random_state).randint(2**31-1))
        self.base_score_ = float(np.clip(y.mean(), 1e-6, 1-1e-6) if self._classification else y.mean())
        self.training_params_ = dict(objective="binary:logistic" if self._classification else "reg:squarederror",
                                    tree_method="hist", device="cpu", booster="gbtree", nthread=self.n_jobs,
                                    eta=self.learning_rate, max_depth=self.max_depth,
                                    min_child_weight=self.min_child_weight, subsample=self.subsample,
                                    colsample_bytree=self.colsample_bytree, reg_lambda=self.reg_lambda,
                                    reg_alpha=self.reg_alpha, gamma=self.gamma, max_bin=self.max_bin,
                                    base_score=self.base_score_, seed=self.seed_, num_parallel_tree=1)
        matrix = xgb.DMatrix(X, label=y, nthread=self.n_jobs)
        self.booster_ = xgb.train(self.training_params_, matrix, num_boost_round=0)
        margin = self.booster_.predict(matrix, output_margin=True).astype(float)
        history = deque(maxlen=self.history_window)
        self.diagnostics_, self.round_times_ = [], []
        self.n_candidates_constructed_ = 0
        self.stop_reason_ = "round_budget"
        started = perf_counter()
        for t in range(self.n_estimators):
            previous_loss = loss(y, margin, self._classification)
            g, h = derivatives(y, margin, self._classification)
            candidates, increments, gains, scores, seeds, hashes, approx = [], [], [], [], [], [], []
            for b in range(self.n_candidates):
                seed = candidate_seed(self.seed_, t, b)
                candidate = continue_once(self.booster_, matrix, self.training_params_, t, seed)
                next_margin = candidate.predict(matrix, output_margin=True).astype(float)
                if not np.isfinite(next_margin).all():
                    raise FloatingPointError("Nonfinite candidate prediction")
                increment = next_margin-margin
                candidates.append(candidate)
                increments.append(increment)
                gains.append(previous_loss-loss(y, next_margin, self._classification))
                scores.append(redundancy(increment, list(history), h, self.redundancy))
                seeds.append(seed)
                approx.append(float(-np.mean(g*increment+0.5*h*increment**2)))
                if self.record_diagnostics:
                    # Hash the appended tree only; parameters and parent trees do not define uniqueness.
                    hashes.append(hashlib.sha256(candidate[t:t+1].save_raw(raw_format="ubj")).hexdigest())
            self.n_candidates_constructed_ += self.n_candidates
            tolerance = 1e-12*max(1., previous_loss)
            chosen = select(gains, scores, self.gain_fraction if self.selection == "diversity" else 1.,
                            diversity=self.selection == "diversity" and bool(history), tolerance=tolerance)
            diagnostic = dict(round=t+1, candidate_gains=gains, candidate_redundancies=scores,
                              candidate_seeds=seeds, taylor_gains=approx, best_gain=max(gains),
                              gain_variance=float(np.var(gains)), unique_candidates=len(set(hashes)) if hashes else None)
            if chosen is None:
                self.stop_reason_ = "no_positive_gain"
                if self.record_diagnostics:
                    self.diagnostics_.append({**diagnostic, "accepted": False, "elapsed": perf_counter()-started})
                break
            self.booster_ = candidates[chosen]
            margin = margin+increments[chosen]
            history.append(increments[chosen])
            elapsed = perf_counter()-started
            self.round_times_.append(elapsed)
            if self.record_diagnostics:
                self.diagnostics_.append({**diagnostic, "accepted": True, "selected_index": chosen,
                    "selected_seed": seeds[chosen], "selected_gain": gains[chosen],
                    "gain_ratio": gains[chosen]/max(gains), "redundancy": scores[chosen],
                    "training_loss": loss(y, margin, self._classification), "elapsed": elapsed,
                    "new_tree_leaves": count_leaves(self.booster_[t:t+1])})
        self.n_estimators_ = self.booster_.num_boosted_rounds()
        self.fit_seconds_ = perf_counter()-started
        self.training_loss_ = loss(y, margin, self._classification)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "booster_")
        X = validate_data(self, X, reset=False, dtype=np.float32)
        return self.booster_.predict(xgb.DMatrix(X, nthread=self.n_jobs), output_margin=True)

    def save_model(self, path):
        check_is_fitted(self, "booster_")
        path = Path(path)
        self.booster_.save_model(path)
        metadata = {"params": self.get_params(), "n_features_in": self.n_features_in_,
                    "n_estimators": self.n_estimators_, "classes": self.classes_.tolist() if self._classification else None}
        # Exported model prediction is portable; this is not a training-resume checkpoint.
        metadata["params"]["random_state"] = self.seed_
        path.with_suffix(path.suffix+".json").write_text(json.dumps(metadata, indent=2))

    @classmethod
    def load_model(cls, path):
        path = Path(path)
        metadata = json.loads(path.with_suffix(path.suffix+".json").read_text())
        model = cls(**metadata["params"])
        model.booster_ = xgb.Booster(model_file=path)
        model.n_features_in_ = metadata["n_features_in"]
        model.n_estimators_ = metadata["n_estimators"]
        model.seed_ = metadata["params"]["random_state"]
        if model._classification:
            model.classes_ = np.asarray(metadata["classes"])
        return model


class CandidateBoostingClassifier(ClassifierMixin, _CandidateBase):
    _classification = True

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1-p, p))

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        return self.classes_[(p >= 0.5).astype(int)]


class CandidateBoostingRegressor(RegressorMixin, _CandidateBase):
    _classification = False

    def predict(self, X):
        return self.decision_function(X)
