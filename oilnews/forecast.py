"""A small forecasting model on top of the judge's scores and the price features, fit walk-forward.

Logistic regression on the direction of the next close (or the close h days ahead), with a mild ridge
penalty, written in numpy so the repository needs nothing beyond pandas. Three feature sets are compared:
prices only, news only, both. Everything out of sample: the model that predicts day t was fit on days
whose outcome was known at t.

The control is the same as everywhere else in this project: shuffle the news scores across days many
times, refit, and see where the real out-of-sample score sits in that distribution."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Market
from .prompt import rsi

PRICE_FEATURES = ("ret_5d", "ret_20d", "rsi14")
NEWS_FEATURES = ("supply", "demand", "surprise", "net")
FEATURE_SETS = {"prices": list(PRICE_FEATURES), "news": list(NEWS_FEATURES), "both": list(PRICE_FEATURES) + list(NEWS_FEATURES)}


# ---- the table ------------------------------------------------------------------------
def price_features(md: Market, dates) -> pd.DataFrame:
    """The three price features the trader also saw, as of each decision date's close."""
    rows = []
    c = md.bars["close"]
    for t in dates:
        w = c.loc[:t]
        rows.append({"decision_date": str(pd.Timestamp(t).date()),
                     "ret_5d": float(w.iloc[-1] / w.iloc[-6] * 100 - 100), "ret_20d": float(w.iloc[-1] / w.iloc[-21] * 100 - 100),
                     "rsi14": rsi(w) - 50.0})
    return pd.DataFrame(rows).set_index("decision_date")


def targets(md: Market, dates, horizons=(1, 5)) -> pd.DataFrame:
    """fwd_h = return in percent from the decision close to the close h sessions later; up_h = its sign."""
    c = md.bars["close"]; idx = md.bars.index
    rows = []
    for t in dates:
        i = idx.get_loc(pd.Timestamp(t)); r = {"decision_date": str(pd.Timestamp(t).date())}
        for h in horizons:
            if i + h < len(idx):
                f = float(c.iloc[i + h] / c.iloc[i] * 100 - 100); r[f"fwd_{h}"] = f; r[f"up_{h}"] = float(f > 0)
            else:
                r[f"fwd_{h}"] = np.nan; r[f"up_{h}"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("decision_date")


def build_table(md: Market, dates, scores: pd.DataFrame, horizons=(1, 5)) -> pd.DataFrame:
    """One row per decision date: price features, the judge's averaged scores, the targets."""
    tab = price_features(md, dates).join(scores[list(NEWS_FEATURES)], how="left").join(targets(md, dates, horizons))
    tab[list(NEWS_FEATURES)] = tab[list(NEWS_FEATURES)].fillna(0.0)    # a day without headlines scores zero
    return tab


# ---- the model ------------------------------------------------------------------------
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100) -> np.ndarray:
    """Ridge-penalised logistic regression by Newton's method. X without intercept; returns [b0, b...]."""
    n, k = X.shape
    A = np.hstack([np.ones((n, 1)), X]); w = np.zeros(k + 1)
    pen = np.full(k + 1, l2); pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + pen * w
        H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.hstack([np.ones((len(X), 1)), X]) @ w)))


def walk_forward(tab: pd.DataFrame, features: list[str], horizon: int = 1, min_train: int = 60, refit_every: int = 5,
                 l2: float = 1.0) -> pd.Series:
    """Out-of-sample probability of a rise for every day from min_train on. The model used on day t was fit
    on the days whose outcome was known by t (so a day's own h-day forward return is never in its training set).
    Features are standardised with the training window's mean and sd."""
    y_col, dates = f"up_{horizon}", list(tab.index)
    out = pd.Series(np.nan, index=tab.index, name="p_up")
    w = mu = sd = None
    for i in range(min_train, len(dates)):
        if (i - min_train) % refit_every == 0 or w is None:
            train = tab.iloc[: i - horizon + 1]                        # outcome known at decision i
            train = train.dropna(subset=[y_col])
            Xtr = train[features].to_numpy(float); ytr = train[y_col].to_numpy(float)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            w = fit_logistic((Xtr - mu) / sd, ytr, l2=l2)
        x = (tab.iloc[[i]][features].to_numpy(float) - mu) / sd
        out.iloc[i] = predict(w, x)[0]
    return out


# ---- scoring --------------------------------------------------------------------------
def score(p: pd.Series, tab: pd.DataFrame, horizon: int = 1) -> dict:
    """Hit rate, Brier skill against 0.5, and the mean forward return of trading the sign, on the out-of-sample days."""
    m = p.notna() & tab[f"up_{horizon}"].notna()
    pp, y, f = p[m].to_numpy(), tab.loc[m, f"up_{horizon}"].to_numpy(), tab.loc[m, f"fwd_{horizon}"].to_numpy()
    brier = np.mean((pp - y) ** 2); base = np.mean((0.5 - y) ** 2)
    side = np.sign(pp - 0.5)
    return {"days": int(m.sum()), "hit_rate": float(np.mean((pp > 0.5) == (y == 1))), "brier_skill": float(1 - brier / base),
            "mean_p_up": float(pp.mean()), "sign_return_pct": float(np.mean(side * f)),
            "t_sign": float(np.mean(side * f) / (np.std(side * f, ddof=1) / np.sqrt(len(f)))) if len(f) > 2 else np.nan}


def run_all(tab: pd.DataFrame, horizons=(1, 5), **kw) -> tuple[pd.DataFrame, dict]:
    """Every feature set at every horizon. Returns the table of scores and the dict of probability series."""
    rows, preds = [], {}
    for h in horizons:
        for name, feats in FEATURE_SETS.items():
            p = walk_forward(tab, feats, horizon=h, **kw); preds[(name, h)] = p
            rows.append({"model": name, "horizon": h, **score(p, tab, h)})
    return pd.DataFrame(rows).set_index(["model", "horizon"]), preds


def shuffle_test(tab: pd.DataFrame, features: list[str], horizon: int = 1, n: int = 500, seed: int = 7, stat: str = "hit_rate",
                 **kw) -> tuple[float, np.ndarray]:
    """The real out-of-sample statistic against n refits with the news scores shuffled across days
    (price features and outcomes stay in place). Returns (real, null distribution)."""
    rng = np.random.default_rng(seed)
    real = score(walk_forward(tab, features, horizon, **kw), tab, horizon)[stat]
    null = np.empty(n)
    news = [f for f in features if f in NEWS_FEATURES]
    for i in range(n):
        t = tab.copy()
        perm = rng.permutation(len(t))
        t[news] = t[news].to_numpy()[perm]
        null[i] = score(walk_forward(t, features, horizon, **kw), t, horizon)[stat]
    return real, null
