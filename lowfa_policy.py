"""Bounded penalties for one-second LowFA inputs. No second inference pass."""

import math

import numpy as np


POLICY_VERSION = "lowfa-speech-v1"
DEFAULT_THRESHOLD = 0.72
PENALTY_STRENGTH = 0.50  # fraction of the original 18% acoustic deduction
MAX_RELATIVE_PENALTY = 0.15

# Column order in the pinned google/yamnet/1 assets/yamnet_class_map.csv.
# Speech, child speech, conversation and narration/monologue.
_SPEECH_COLUMNS = (0, 1, 2, 3)
_COUGH_COLUMN = 42


def voice_scores(scores):
    """Average speech over frames, but protect even a short cough in one frame."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or not scores.shape[0] or scores.shape[1] != 521:
        raise ValueError(f"Unexpected YAMNet scores shape: {scores.shape}")
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Invalid YAMNet scores")
    speech = scores[:, _SPEECH_COLUMNS].max(axis=1).mean()
    cough = scores[:, _COUGH_COLUMN].max()
    return float(speech), float(cough)


def relative_penalty(*, speech, cough, crest, flatness):
    """Return a fraction of the raw LowFA score, never a boost or a veto."""
    if not (0 <= speech <= 1 and 0 <= cough <= 1 and
            math.isfinite(crest) and crest >= 0 and
            math.isfinite(flatness) and flatness >= 0):
        raise ValueError("Invalid penalty inputs")

    # A 1000-sample smoothed peak divided by a 16000-sample RMS cannot
    # reach 7.1. Use the actual peak. Penalize only signals that are
    # both tonal and weakly peaked.
    weak_peak = max(0.0, 1.0 - crest / 7.1)
    tonal = max(0.0, 1.0 - flatness / 0.04)
    acoustic = PENALTY_STRENGTH * 0.18 * weak_peak * tonal

    # These are trial settings, not calibrated class probabilities.
    # Increase the deduction gradually from 0.40 to 0.85 speech evidence.
    speech_weight = min(1.0, max(0.0, (speech - 0.40) / 0.45))
    deduction = min(MAX_RELATIVE_PENALTY, acoustic + MAX_RELATIVE_PENALTY * speech_weight)
    # A cough in either frame can coexist with speech in the other.
    return deduction * max(0.0, 1.0 - cough / 0.10)
