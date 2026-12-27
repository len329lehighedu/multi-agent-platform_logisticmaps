"""Single input validator shared by all tabs.

Every check raises ValueError with a readable message; nothing returns
placeholder values, so bad input never starts a computation.
"""
import math

from engine.config import R_MIN_LIMIT, R_MAX_LIMIT, NOISE_MAX, D0_MIN, D0_MAX, N_OBS_MIN, N_OBS_MAX


def _finite_number(value, name):
    """Return value as float, rejecting non-numeric, NaN and inf."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got a boolean.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}.")
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return number


def check_r_range(r_min, r_max):
    """Validate an r range: finite, 0 < r <= 4 and r_min < r_max."""
    lo = _finite_number(r_min, "r min")
    hi = _finite_number(r_max, "r max")
    if not (R_MIN_LIMIT <= lo <= R_MAX_LIMIT and R_MIN_LIMIT <= hi <= R_MAX_LIMIT):
        raise ValueError("r min and r max must lie within [0, 4].")
    if lo >= hi:
        raise ValueError("r min must be smaller than r max.")
    return lo, hi


def check_r(r, name="r"):
    """Validate a single r in (0, 4]."""
    value = _finite_number(r, name)
    if not (0.0 < value <= R_MAX_LIMIT):
        raise ValueError(f"{name} must be in (0, 4], got {value}.")
    return value


def check_noise_sd(noise_sd):
    """Validate noise standard deviation in (0, 0.1]."""
    value = _finite_number(noise_sd, "noise sd")
    if not (0.0 < value <= NOISE_MAX):
        raise ValueError(f"noise sd must be in (0, {NOISE_MAX}], got {value}.")
    return value


def check_d0(d0):
    """Validate initial separation in [1e-12, 1e-2]."""
    value = _finite_number(d0, "d0")
    if not (D0_MIN <= value <= D0_MAX):
        raise ValueError(f"d0 must be in [{D0_MIN}, {D0_MAX}], got {value}.")
    return value


def check_n_obs(n_obs):
    """Validate observation count as an integer in [50, 1000]."""
    value = _finite_number(n_obs, "n obs")
    if value != int(value):
        raise ValueError(f"n obs must be an integer, got {n_obs}.")
    count = int(value)
    if not (N_OBS_MIN <= count <= N_OBS_MAX):
        raise ValueError(f"n obs must be in [{N_OBS_MIN}, {N_OBS_MAX}], got {count}.")
    return count
