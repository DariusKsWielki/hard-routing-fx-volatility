"""GARCH(1,1) and EGARCH(1,1) benchmarks (Student-t innovations, zero mean) on hourly log returns.

For each walk-forward window the parameters are estimated on the returns of the training period
(the TRAIN_YEARS years before the test start, nothing from the test period). The fitted model is
then run through the test period with the parameters held fixed: the forecast made at row t uses
returns up to and including r_t only. Forecasts are mapped to the two targets:

  y_abs  : E|r_{t+1}| = sigma_{t+1} * E|eps|, eps a unit-variance Student-t variable
  y_rv24 : log( sqrt( mean_{h=1..24} E_t[sigma^2_{t+h}] ) + 1e-6 )   (same 1e-6 as the target)

and then to the standardised scale of the neural models: (forecast - mu) / sd with the training
mean and standard deviation of the target, clipped to +/- CLIP_Z like the target.

Optional intraday-periodicity adjustment (``seasonal=True``, variants GARCH_S / EGARCH_S): returns
are divided by an hour-of-day scale s_h = sqrt(mean r^2 in hour h) / overall RMS, estimated on the
training period; the model is fitted to r_t / s_h(t) and the variance forecast for row t+k is
multiplied by s_h(t+k)^2 (the hour of a future bar is calendar information, not a future price).
"""
import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln

from . import config as C

SCALE = 1000.0          # returns are multiplied by 1000 for a numerically stable likelihood


def t_abs_mean(nu):
    """E|eps| for a Student-t variable with nu degrees of freedom scaled to unit variance."""
    return float(2 * np.sqrt(nu - 2) * np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / (np.sqrt(np.pi) * (nu - 1)))


def garch_forecasts(r, dates, te, ts, kind="GARCH", horizon=24, sims=500, seed=0, seasonal=False):
    """Variance forecasts for the origins ``te`` (rows of the full sample).

    Returns dict(var1=E_t sigma^2_{t+1}, var_mean=mean_{h<=horizon} E_t sigma^2_{t+h}, params, nu).
    """
    from arch import arch_model
    d = pd.to_datetime(dates)
    ts = pd.Timestamp(ts)
    a = int(np.searchsorted(d, ts - pd.DateOffset(years=C.TRAIN_YEARS)))
    b = int(np.searchsorted(d, ts))                      # first row of the test period
    a = max(a, 1)                                         # r[0] is a placeholder (0)
    y = r[a:te[-1] + 1] * SCALE                           # nothing after the last forecast origin
    hour = d.hour.values
    if seasonal:
        rt = r[a:b]
        ms = pd.Series(rt ** 2).groupby(hour[a:b]).mean().reindex(range(24)).fillna(np.mean(rt ** 2)).values
        s_h = np.sqrt(ms / np.mean(rt ** 2))
        y = y / s_h[hour[a:te[-1] + 1]]
    if kind == "GARCH":
        am = arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    elif kind == "EGARCH":
        am = arch_model(y, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="t", rescale=False)
    else:
        raise ValueError(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(last_obs=b - a, disp="off", options={"maxiter": 1000})
        start = int(te[0] - a)
        if kind == "GARCH":
            fc = res.forecast(horizon=horizon, start=start, reindex=False, method="analytic")
        else:   # EGARCH has no closed-form multi-step variance forecast: simulation
            fc = res.forecast(horizon=horizon, start=start, reindex=False, method="simulation",
                              simulations=sims, random_state=np.random.RandomState(seed))
    v = fc.variance.values / SCALE ** 2                   # rows: origins start .. end
    pos = te - a - start
    v = v[pos]
    if seasonal:
        fut = np.minimum(te[:, None] + np.arange(1, horizon + 1), len(hour) - 1)
        v = v * s_h[hour[fut]] ** 2
    return dict(var1=v[:, 0], var_mean=v.mean(1), params=res.params, nu=float(res.params["nu"]),
                converged=int(res.convergence_flag == 0), n_fit=b - a)


def to_target(fc, target):
    """Raw-scale forecast of the target from the variance forecasts."""
    if target == "abs":
        return np.sqrt(fc["var1"]) * t_abs_mean(fc["nu"])
    return np.log(np.sqrt(fc["var_mean"]) + 1e-6)
