import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

# The simulation builds cumulative probabilities in this order.
EXAM_TYPES = {
    "Screen Mammo": "screen",
    "Dx Mammo + Dx US": "dx mammo us",
    "Dx Mammo": "dx mammo",
    "Dx US": "dx us",
    "Bx US": "us bx",
    "Bx Mammo": "mammo bx",
    "Screen US": "screen us",
    "Bx MRI": "mri-guided bx",
    "MRI": "mri",
}

def screener_type_1ss(number):
    if number <= 0.7:
        patient_type = 'screen + dx mammo us'
    elif 0.85 >= number > 0.7:
        patient_type = 'screen + dx mammo'
    else:
        patient_type = 'screen + dx us'
    return patient_type

@lru_cache(maxsize=None)
def load_exam_percent(site):
    path = DATA_DIR / f"exam_percent_{site}.csv"
    return pd.read_csv(path).set_index("exam_type_new").loc[list(EXAM_TYPES)]

def exam_type_prob(time, *, site):
    hour = math.floor(time) + 7
    weights = load_exam_percent(site)[f"h_{hour}"]
    return {EXAM_TYPES[label]: weight for label, weight in weights.items()}

@lru_cache(maxsize=None)
def load_no_show_rates(site):
    """Read historical no-show probabilities keyed by clock hour and exam type."""
    path = DATA_DIR / f"no_show_{site}.csv"
    frame = pd.read_csv(path).set_index("hour", verify_integrity=True)
    columns = [label for label in EXAM_TYPES if label in frame.columns]
    rates = frame[columns].rename(columns=EXAM_TYPES).apply(pd.to_numeric).stack()
    if ((rates < 0) | (rates > 1)).any():
        raise ValueError(f"No-show probabilities must be between 0 and 1 in {path}")
    return rates.to_dict()
