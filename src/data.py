"""Synthetic vibration signals of a rotating machine (4 classes).

The same formulas are implemented in C++ (cpp/src/signal.cpp) so the Qt demo can
generate fresh signals without Python. Keep both files in sync.

Physics in one paragraph: an accelerometer on a bearing housing sees the shaft
rotation frequency f_r (1x). Imbalance inflates the 1x component, misalignment
inflates 2x/3x harmonics, and a local bearing defect produces short impacts at a
fault frequency (a few times f_r) that ring a structural resonance (hundreds of Hz)
which decays exponentially.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["normal", "imbalance", "misalignment", "bearing_fault"]
FS = 1024.0          # sampling rate, Hz
LENGTH = 256         # samples per window (0.25 s)


def make_signal(label: int, rng: np.random.Generator, noise: float | None = None) -> np.ndarray:
    """Return one float32 window of length LENGTH for class `label`."""
    t = np.arange(LENGTH) / FS
    fr = rng.uniform(20.0, 30.0)                 # shaft speed 1200..1800 rpm
    ph1, ph2, ph3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    sigma = rng.uniform(0.3, 1.0) if noise is None else noise
    gain = rng.uniform(0.7, 1.3)                 # unknown sensor sensitivity

    a1, a2, a3 = rng.uniform(0.8, 1.5), rng.uniform(0.1, 0.4), 0.0
    if label == 1:                                # imbalance: strong 1x
        a1 = rng.uniform(1.4, 2.4)
    elif label == 2:                              # misalignment: strong 2x and 3x
        a2 = rng.uniform(0.5, 1.1)
        a3 = rng.uniform(0.1, 0.4)

    x = (a1 * np.sin(2 * np.pi * fr * t + ph1)
         + a2 * np.sin(2 * np.pi * 2 * fr * t + ph2)
         + a3 * np.sin(2 * np.pi * 3 * fr * t + ph3))

    if label == 3:                                # bearing fault: decaying impacts
        k = rng.uniform(3.0, 5.0)                 # fault frequency = k * f_r
        fres = rng.uniform(250.0, 350.0)          # structural resonance, Hz
        amp = rng.uniform(0.6, 1.6)
        decay = 60.0                              # 1/s
        period = 1.0 / (k * fr)
        t0 = rng.uniform(0.0, period)
        while t0 < t[-1]:
            dt = t - t0
            mask = dt >= 0
            x[mask] += amp * np.exp(-decay * dt[mask]) * np.sin(2 * np.pi * fres * dt[mask])
            t0 += period

    x = gain * x + rng.normal(0.0, sigma, size=LENGTH)
    return x.astype(np.float32)


def make_dataset(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Balanced dataset: X shape (n, 1, LENGTH) float32, y shape (n,) int64."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % len(CLASSES)
    rng.shuffle(y)
    X = np.stack([make_signal(int(lbl), rng) for lbl in y])[:, None, :]
    return X, y.astype(np.int64)
