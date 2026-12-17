"""Residual-acceleration predictors. Each learns  (x,y,z,vx,vy,vz) -> (dx,dy,dz)  from the drone's own flight log."""
import numpy as np

MAX_ROWS = 600   # context cap (TabPFN on CPU); the most recent rows plus a random sample of older ones


def _cap(X, Y, rng):
    if len(X) <= MAX_ROWS:
        return X, Y
    keep = np.r_[np.arange(len(X) - MAX_ROWS // 2, len(X)), rng.choice(len(X) - MAX_ROWS // 2, MAX_ROWS // 2, replace=False)]
    return X[keep], Y[keep]


class DOB:
    """Classic disturbance observer: assume the next residual equals a smoothed version of the latest one."""
    online = True
    name = "disturbance observer"
    def __init__(self, alpha=0.6): self.alpha, self.d = alpha, np.zeros(3)
    def fit(self, X, Y, t): pass
    def predict(self, X, last):
        if last is not None: self.d = self.alpha * self.d + (1 - self.alpha) * last[0]
        return self.d[None]


class Ridge:
    online = False
    name = "ridge (linear)"
    def __init__(self): self.rng = np.random.default_rng(0)
    def fit(self, X, Y, t):
        from sklearn.linear_model import Ridge as R
        X, Y = _cap(X, Y, self.rng); self.m = R(alpha=1.0).fit(X, Y)
    def predict(self, X, last=None): return self.m.predict(X)


class LGBM:
    online = False
    name = "LightGBM"
    def __init__(self): self.rng = np.random.default_rng(0)
    def fit(self, X, Y, t):
        import lightgbm as lgb
        X, Y = _cap(X, Y, self.rng)
        self.ms = [lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=5, verbose=-1, n_jobs=2).fit(X, Y[:, j]) for j in range(3)]
    def predict(self, X, last=None): return np.stack([m.predict(X) for m in self.ms], 1)


class TabPFNLocal:
    """Open-weights TabPFN running on the drone's CPU, re-fit on the flight log every few seconds."""
    online = False
    def __init__(self, version="v2", n_estimators=1):
        self.version, self.n_est, self.rng = version, n_estimators, np.random.default_rng(0)
        self.name = f"TabPFN {version} (local CPU)"
    def fit(self, X, Y, t):
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        X, Y = _cap(X, Y, self.rng)
        mv = {"v2": ModelVersion.V2, "v2.5": ModelVersion.V2_5}[self.version]
        self.ms = [TabPFNRegressor.create_default_for_version(mv, device="cpu", n_estimators=self.n_est, fit_mode="fit_with_cache",
                                                              ignore_pretraining_limits=True).fit(X, Y[:, j]) for j in range(3)]
    def predict(self, X, last=None): return np.stack([m.predict(X) for m in self.ms], 1)


class _Hist:
    hist = True


class LGBMHist(_Hist, LGBM):
    name = "LightGBM + last residual"


class TabPFNHist(_Hist, TabPFNLocal):
    def __init__(self):
        super().__init__("v2"); self.name = "TabPFN v2 + last residual"


REGISTRY = {"lgbm_hist": LGBMHist, "tabpfn_hist": TabPFNHist, "dob": DOB, "ridge": Ridge, "lgbm": LGBM, "tabpfn_v2": lambda: TabPFNLocal("v2")}
