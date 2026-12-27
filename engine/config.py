"""Numerical constants shared by the logistic map engine and tabs."""
SEED = 20240601
N_R_GRID = 600
TRANSIENT = 1000
KEPT = 150
LYAP_STEPS = 2000
LYAP_TRANSIENT = 1000
MAX_ITER = 5000
FORECAST_ENSEMBLE = 400
FORECAST_STEPS = 60
TRAIN_FRACTION = 0.7
LOG_CLIP = 1e-12
HORIZON_THRESHOLD = 0.1
CONTROL_WIDTH = 360

# Valid range of r for the logistic map; orbits stay in [0, 1].
R_MIN_LIMIT = 0.0
R_MAX_LIMIT = 4.0
# Noise and initial-separation bounds used by the input validator.
NOISE_MAX = 0.1
D0_MIN = 1e-12
D0_MAX = 1e-2
# Observation count bounds for the recovery tab.
N_OBS_MIN = 50
N_OBS_MAX = 1000
