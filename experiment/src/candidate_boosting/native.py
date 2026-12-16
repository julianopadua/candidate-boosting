"""Native references with the same training-only initial intercept."""
from time import perf_counter
import numpy as np
import xgboost as xgb


class RoundClock(xgb.callback.TrainingCallback):
    def before_training(self, model):
        self.started = perf_counter()
        self.times = []
        return model

    def after_iteration(self, model, epoch, evals_log):
        self.times.append(perf_counter()-self.started)
        return False


class WallClockStop(xgb.callback.TrainingCallback):
    """Stop after the first completed round whose wall time meets a deadline."""

    def __init__(self, deadline):
        self.deadline = deadline

    def after_iteration(self, model, epoch, evals_log):
        return perf_counter() >= self.deadline


class _MeanStart:
    def fit(self, X, y, **kwargs):
        classification = isinstance(self, xgb.XGBClassifier)
        self.base_score = float(np.clip(np.mean(y), 1e-6, 1-1e-6) if classification else np.mean(y))
        clock = RoundClock()
        extra = list(kwargs.pop("callbacks", None) or [])
        self.callbacks = [clock, *extra]
        super().fit(X, y, **kwargs)
        self.round_times_ = clock.times
        return self


class MeanXGBClassifier(_MeanStart, xgb.XGBClassifier):
    pass


class MeanXGBRegressor(_MeanStart, xgb.XGBRegressor):
    pass
