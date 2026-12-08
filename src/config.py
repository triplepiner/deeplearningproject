"""Shared constants and paths for the EventFlow project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
PRED_DIR = RESULTS_DIR / "preds"
ART_DIR = ROOT / "artifacts"
LOG_PATH = RESULTS_DIR / "experiment_log.csv"

RANDOM_STATE = 2210
N_FOLDS = 5

# Test prefixes contain 90..220 observed events, so the event to predict is at
# 0-based position 90..220. In a training sequence, the prediction made after
# observing positions 0..t is "test-like" when 89 <= t <= 219.
EVAL_T_MIN = 89
EVAL_T_MAX = 219
MAX_LEN = 250

EVENTS = [
    "COMPONENT_REPLACED", "CONTROL_ALERT", "COOLING_ACTIVATED", "COOLING_FAULT",
    "EMERGENCY_STOP", "LOAD_DECREASE", "LOAD_INCREASE", "MAINTENANCE_CHECK",
    "PRESSURE_WARNING", "RECOVERY", "ROUTINE_CHECK", "SENSOR_RESET",
    "TEMP_WARNING", "VIBRATION_WARNING",
]
N_CLASSES = len(EVENTS)
EV2ID = {e: i for i, e in enumerate(EVENTS)}

SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading",
    "vibration_probe_b", "pressure_reading", "power_draw", "coolant_flow",
    "control_signal", "ambient_index", "efficiency_estimate", "acoustic_level",
    "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]
# Categorical context. `subsystem` is a deterministic function of event_type
# (verified in EDA), so it is dropped as redundant.
CATS = ["severity", "shift_code", "operator_group", "device_family", "firmware_channel"]
