"""Vectorised logistic map: bifurcation, Lyapunov, recovery and forecast.

The map x_{n+1} = r x_n (1 - x_n) is iterated for many r at once with numpy.
The engine never imports Bokeh so it can be tested on its own.
"""
import numpy as np

from engine.config import (
    SEED, N_R_GRID, TRANSIENT, KEPT, LYAP_STEPS, LYAP_TRANSIENT, MAX_ITER,
    FORECAST_ENSEMBLE, TRAIN_FRACTION, LOG_CLIP, HORIZON_THRESHOLD,
)
from engine.check_inputs import check_r_range, check_r, check_noise_sd, check_d0, check_n_obs


# Fixed initial conditions avoid 0, 0.5 and 1 (the special points of the map).
_X0_POOL = np.array([0.2, 0.3, 0.7, 0.15, 0.85, 0.42, 0.61, 0.33])


def _x0_grid(n, seed):
    """Seeded initial conditions in (0.05, 0.95) excluding 0.5."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.05, 0.95, size=n)
    x0 = np.where(np.abs(x0 - 0.5) < 1e-6, 0.4, x0)
    return x0


def iterate_map(r, x0, steps):
    """Iterate x <- r x (1 - x) for arrays r and x0; return the final states."""
    if steps < 0 or steps > MAX_ITER:
        raise ValueError(f"steps must be in [0, {MAX_ITER}].")
    x = np.asarray(x0, dtype=float).copy()
    r = np.asarray(r, dtype=float)
    for _ in range(steps):
        x = r * x * (1.0 - x)
    return x


def _r_grid(r_min, r_max, n=N_R_GRID):
    """Bounded grid of r values between the validated limits."""
    return np.linspace(r_min, r_max, n)


def bifurcation_points(r_min, r_max):
    """Attractor samples for each r on a bounded grid.

    Returns (r_rep, x_att): each grid r is repeated KEPT times, paired with
    its KEPT post-transient states, so the output size is N_R_GRID * KEPT.
    """
    lo, hi = check_r_range(r_min, r_max)
    r = _r_grid(lo, hi)
    x = iterate_map(r, _x0_grid(r.size, SEED), TRANSIENT)
    kept = np.empty((KEPT, r.size))
    for k in range(KEPT):
        x = r * x * (1.0 - x)
        kept[k] = x
    r_rep = np.repeat(r[np.newaxis, :], KEPT, axis=0).ravel()
    return r_rep, kept.ravel()


def _lyapunov_for(r, x0, steps, transient):
    """Average ln|r(1-2x)| over post-transient steps, vectorised over r."""
    x = iterate_map(r, x0, transient)
    total = np.zeros_like(r)
    for _ in range(steps):
        deriv = np.abs(r * (1.0 - 2.0 * x))
        total += np.log(np.maximum(deriv, LOG_CLIP))
        x = r * x * (1.0 - x)
    return total / steps


def lyapunov_grid(r_min, r_max):
    """Lyapunov exponent on the bounded r grid (2000 steps after 1000 transient)."""
    lo, hi = check_r_range(r_min, r_max)
    r = _r_grid(lo, hi)
    lam = _lyapunov_for(r, _x0_grid(r.size, SEED), LYAP_STEPS, LYAP_TRANSIENT)
    return r, lam


def lyapunov_single(r, steps=LYAP_STEPS, transient=LYAP_TRANSIENT, x0=0.3):
    """Lyapunov exponent at one r (used by the oracle tests)."""
    value = check_r(r)
    lam = _lyapunov_for(np.array([value]), np.array([x0]), steps, transient)
    return float(lam[0])


def simulate_noisy_series(r_true, noise_sd, n_obs, seed=SEED):
    """Simulate a logistic orbit and add Gaussian observation noise.

    Returns (n, x_clean, y_noisy), where y = x + N(0, noise_sd^2).
    """
    r = check_r(r_true, "r true")
    sd = check_noise_sd(noise_sd)
    count = check_n_obs(n_obs)
    rng = np.random.default_rng(seed)
    x0 = float(rng.uniform(0.05, 0.95))
    if abs(x0 - 0.5) < 1e-6:
        x0 = 0.4
    x = np.empty(count)
    cur = x0
    burn = TRANSIENT
    for _ in range(burn):
        cur = r * cur * (1.0 - cur)
    for i in range(count):
        cur = r * cur * (1.0 - cur)
        x[i] = cur
    y = x + rng.normal(0.0, sd, size=count)
    n = np.arange(count)
    return n, x, y


def split_train_test(y):
    """Contiguous time split: first 70% train, last 30% test."""
    cut = int(round(TRAIN_FRACTION * len(y)))
    return y[:cut], y[cut:], cut


def fit_r_one_step(y_train):
    """Closed-form least squares for r on the training block only.

    The model y_{n+1} = r y_n (1 - y_n) is linear in r, with regressor
    g_n = y_n (1 - y_n). Result is clipped to (0, 4].
    """
    y = np.asarray(y_train, dtype=float)
    if y.size < 3:
        raise ValueError("Training block needs at least 3 points.")
    g = y[:-1] * (1.0 - y[:-1])
    denom = float(np.sum(g * g))
    if denom <= 0.0:
        raise ValueError("Training block has no variation; cannot fit r.")
    r_hat = float(np.sum(y[1:] * g) / denom)
    return float(np.clip(r_hat, 1e-6, 4.0))


def predict_one_step(r_hat, y_prev):
    """One-step predictions r_hat * y_n (1 - y_n) for an array of states."""
    y = np.asarray(y_prev, dtype=float)
    return r_hat * y * (1.0 - y)


def held_out_metrics(r_hat, y_test, r_true):
    """Held-out one-step RMSE on the test block and |r_hat - r_true|.

    Test pairs (y_n, y_{n+1}) are drawn only from the test block.
    """
    y = np.asarray(y_test, dtype=float)
    if y.size < 2:
        raise ValueError("Test block needs at least 2 points.")
    pred = predict_one_step(r_hat, y[:-1])
    rmse = float(np.sqrt(np.mean((y[1:] - pred) ** 2)))
    return rmse, abs(float(r_hat) - float(r_true))


def sse_profile(y_train, r_grid):
    """Sum of squared one-step errors on the training block for each r."""
    y = np.asarray(y_train, dtype=float)
    r = np.asarray(r_grid, dtype=float)
    g = y[:-1] * (1.0 - y[:-1])
    resid = y[1:][np.newaxis, :] - r[:, np.newaxis] * g[np.newaxis, :]
    return np.sum(resid * resid, axis=1)


def forecast_pair(r, d0, seed=SEED, steps=MAX_ITER):
    """Iterate two orbits a distance d0 apart and report their separation.

    Returns (n, separation, fit_line, horizon). The fitted line is a least
    squares line through ln(separation) inside 10*d0 < sep < 1e-3.
    The horizon is the first step where separation exceeds 0.1, or None.
    """
    value = check_r(r)
    delta = check_d0(d0)
    x0 = float(np.random.default_rng(seed).uniform(0.05, 0.95))
    if abs(x0 - 0.5) < 1e-6:
        x0 = 0.4
    a = np.empty(steps + 1)
    b = np.empty(steps + 1)
    a[0] = x0
    b[0] = x0 + delta
    for i in range(steps):
        a[i + 1] = value * a[i] * (1.0 - a[i])
        b[i + 1] = value * b[i] * (1.0 - b[i])
    sep = np.abs(a - b)
    sep = np.maximum(sep, LOG_CLIP)
    n = np.arange(steps + 1)
    fit_line = _window_fit_line(n, sep, delta)
    above = np.nonzero(sep > HORIZON_THRESHOLD)[0]
    horizon = int(above[0]) if above.size else None
    return n, sep, fit_line, horizon


def _window_fit_line(n, sep, delta):
    """Line through ln(sep) in the window 10*delta < sep < 1e-3."""
    mask = (sep > 10.0 * delta) & (sep < 1e-3)
    if np.count_nonzero(mask) < 2:
        return np.full_like(sep, np.nan)
    slope, intercept = np.polyfit(n[mask], np.log(sep[mask]), 1)
    return np.exp(intercept + slope * n)


def forecast_ensemble_slope(r, d0, n_pairs=FORECAST_ENSEMBLE, steps=None):
    """Ensemble growth rate of ln separation per step.

    Averages ln(separation) over n_pairs seeded starts, then fits a slope in
    the window 10*d0 < sep < 1e-3. Returns (n, mean_log_sep, slope, lambda).
    lambda is the closed form for r=4 and the Lyapunov average otherwise.
    """
    value = check_r(r)
    delta = check_d0(d0)
    horizon_steps = steps if steps is not None else 60
    rng = np.random.default_rng(SEED)
    x0 = rng.uniform(0.05, 0.95, size=n_pairs)
    x0 = np.where(np.abs(x0 - 0.5) < 1e-6, 0.4, x0)
    a = x0.copy()
    b = x0 + delta
    log_sum = np.zeros(horizon_steps + 1)
    log_sum[0] = np.mean(np.log(np.maximum(np.abs(a - b), LOG_CLIP)))
    for i in range(horizon_steps):
        a = value * a * (1.0 - a)
        b = value * b * (1.0 - b)
        sep = np.maximum(np.abs(a - b), LOG_CLIP)
        log_sum[i + 1] = np.mean(np.log(sep))
    n = np.arange(horizon_steps + 1)
    mean_sep = np.exp(log_sum)
    mask = (mean_sep > 10.0 * delta) & (mean_sep < 1e-3)
    if np.count_nonzero(mask) >= 2:
        slope = float(np.polyfit(n[mask], log_sum[mask], 1)[0])
    else:
        slope = float('nan')
    if abs(value - 4.0) < 1e-12:
        lam = float(np.log(2.0))
    else:
        lam = lyapunov_single(value)
    return n, log_sum, slope, lam


class LogisticEngine:
    """Thin façade over the vectorised functions; one instance per session."""

    def bifurcation(self, r_min, r_max):
        return bifurcation_points(r_min, r_max)

    def lyapunov(self, r_min, r_max):
        return lyapunov_grid(r_min, r_max)

    def recovery(self, r_true, noise_sd, n_obs):
        n, x, y = simulate_noisy_series(r_true, noise_sd, n_obs)
        y_train, y_test, cut = split_train_test(y)
        r_hat = fit_r_one_step(y_train)
        rmse, err = held_out_metrics(r_hat, y_test, r_true)
        grid = np.linspace(0.5, 4.0, 400)
        sse = sse_profile(y_train, grid)
        return {"n": n, "x": x, "y": y, "cut": cut, "r_hat": r_hat,
                "rmse": rmse, "error": err, "grid": grid, "sse": sse,
                "r_true": float(r_true),
                "pred": predict_one_step(r_hat, y[:-1])}

    def forecast(self, r, d0):
        return forecast_pair(r, d0)

    def ensemble(self, r, d0):
        return forecast_ensemble_slope(r, d0)
