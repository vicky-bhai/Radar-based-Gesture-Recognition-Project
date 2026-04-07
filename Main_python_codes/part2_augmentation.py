"""
RD-03E Gesture Dataset Augmentation
Part 2: Time shifting, noise injection, scaling, warping

Usage:
    python part2_augmentation.py

Input:  gesture_data/ (from Part 1)
Output: gesture_data_augmented/ (augmented CSV + combined npy files)
"""

import os
import csv
import numpy as np
from pathlib import Path
import random

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
WINDOW_SIZE = 64
DATA_DIR    = "gesture_data"
AUG_DIR     = "gesture_data_augmented"
AUG_PER_SAMPLE = 8   # How many augmented copies per original sample
TARGET_PER_CLASS = 500

GESTURE_LABELS = {
    0: "no_gesture",
    1: "wave",
    2: "push",
    3: "hold",
    4: "move_up",
    5: "move_down",
}

np.random.seed(42)
random.seed(42)


# ─────────────────────────────────────────────
# Augmentation Functions
# ─────────────────────────────────────────────

def time_shift(x: np.ndarray, max_shift: int = 8) -> np.ndarray:
    """Shift signal left or right; fill edges with edge value."""
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return x.copy()
    out = np.empty_like(x)
    if shift > 0:
        out[:shift] = x[0]
        out[shift:] = x[:-shift]
    else:
        out[shift:] = x[-1]
        out[:shift] = x[-shift:]
    return out


def add_gaussian_noise(x: np.ndarray, sigma: float = 0.03) -> np.ndarray:
    """Add zero-mean Gaussian noise."""
    noise = np.random.normal(0, sigma, size=x.shape)
    return np.clip(x + noise, 0.0, 1.0)


def scale_amplitude(x: np.ndarray, scale_range=(0.8, 1.2)) -> np.ndarray:
    """Randomly scale amplitude while keeping min at 0."""
    scale = random.uniform(*scale_range)
    mean  = x.mean()
    out   = mean + scale * (x - mean)
    return np.clip(out, 0.0, 1.0)


def time_warp(x: np.ndarray, sigma: float = 0.15, knots: int = 4) -> np.ndarray:
    """Apply smooth random time-warping using cubic interpolation."""
    from scipy.interpolate import CubicSpline
    orig_steps = np.linspace(0, 1, len(x))
    # Random knot positions
    knot_x = np.linspace(0, 1, knots + 2)
    knot_y = knot_x + np.random.normal(0, sigma, size=knot_x.shape)
    knot_y[0] = 0.0
    knot_y[-1] = 1.0
    # Ensure monotonic by sorting
    knot_y = np.sort(knot_y)
    cs      = CubicSpline(knot_x, knot_y)
    new_steps = np.clip(cs(orig_steps), 0.0, 1.0)
    # Resample
    warped = np.interp(new_steps, orig_steps, x)
    return warped.astype(np.float32)


def magnitude_warp(x: np.ndarray, sigma: float = 0.1, knots: int = 4) -> np.ndarray:
    """Multiply signal by a smooth random curve."""
    from scipy.interpolate import CubicSpline
    knot_x = np.linspace(0, 1, knots + 2)
    knot_y = np.random.normal(1.0, sigma, size=knot_x.shape)
    cs     = CubicSpline(knot_x, knot_y)
    curve  = cs(np.linspace(0, 1, len(x)))
    return np.clip(x * curve, 0.0, 1.0).astype(np.float32)


def window_slice(x: np.ndarray, reduce_ratio: float = 0.9) -> np.ndarray:
    """Crop a sub-window and resize back to WINDOW_SIZE."""
    target_len = int(len(x) * reduce_ratio)
    start = random.randint(0, len(x) - target_len)
    sliced = x[start: start + target_len]
    return np.interp(
        np.linspace(0, 1, len(x)),
        np.linspace(0, 1, len(sliced)),
        sliced
    ).astype(np.float32)


def flip_signal(x: np.ndarray) -> np.ndarray:
    """Flip signal vertically (invert)."""
    return (1.0 - x).astype(np.float32)


def baseline_drift(x: np.ndarray, drift: float = 0.05) -> np.ndarray:
    """Add a slow linear drift."""
    d = np.linspace(0, random.uniform(-drift, drift), len(x))
    return np.clip(x + d, 0.0, 1.0).astype(np.float32)


# Pool of all augmentation functions with weights
AUG_FUNCS = [
    (time_shift,      0.9),
    (add_gaussian_noise, 0.9),
    (scale_amplitude, 0.8),
    (time_warp,       0.6),
    (magnitude_warp,  0.6),
    (window_slice,    0.5),
    (baseline_drift,  0.7),
]

def augment_sample(x: np.ndarray, n_transforms: int = 2) -> np.ndarray:
    """Apply 2–3 random augmentations to a sample."""
    out = x.copy()
    funcs = [f for f, w in AUG_FUNCS if random.random() < w]
    random.shuffle(funcs)
    for fn in funcs[:n_transforms]:
        try:
            out = fn(out)
        except Exception:
            pass  # skip failed transform
    return out.astype(np.float32)


# ─────────────────────────────────────────────
# Load original data
# ─────────────────────────────────────────────

def load_original():
    X, y = [], []
    for label_id, label_name in GESTURE_LABELS.items():
        folder = os.path.join(DATA_DIR, label_name)
        if not os.path.exists(folder):
            print(f"[WARN] Missing folder: {folder} — skipping")
            continue
        files = [f for f in os.listdir(folder) if f.endswith('.csv')]
        for fname in files:
            path = os.path.join(folder, fname)
            vals = []
            with open(path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    vals.append(float(row['distance_cm']))
            if len(vals) == WINDOW_SIZE:
                X.append(vals)
                y.append(label_id)
    if not X:
        print("[INFO] No real data found — generating SYNTHETIC base samples for demonstration")
        X, y = generate_synthetic_base()
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def generate_synthetic_base(n_per_class: int = 30) -> tuple:
    """Create plausible synthetic base samples for each gesture class."""
    t   = np.linspace(0, 1, WINDOW_SIZE)
    X, y = [], []
    rng = np.random.default_rng(0)

    def norm(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-8)

    for _ in range(n_per_class):
        # no_gesture: mostly flat ~0.4–0.6 + tiny noise
        x = np.full(WINDOW_SIZE, 0.5) + rng.normal(0, 0.02, WINDOW_SIZE)
        X.append(norm(x)); y.append(0)

        # wave: single sine bump up then down
        x = 0.4 + 0.35 * np.sin(np.pi * t) + rng.normal(0, 0.02, WINDOW_SIZE)
        X.append(norm(x)); y.append(1)

        # push: fast decrease then recover
        x = np.concatenate([np.linspace(0.8, 0.2, 20),
                             np.linspace(0.2, 0.75, 44)]) + rng.normal(0, 0.02, WINDOW_SIZE)
        X.append(norm(x)); y.append(2)

        # hold: flat near 0.3
        x = np.full(WINDOW_SIZE, 0.3) + rng.normal(0, 0.015, WINDOW_SIZE)
        X.append(norm(x)); y.append(3)

        # move_up: monotone increase
        x = np.linspace(0.2, 0.9, WINDOW_SIZE) + rng.normal(0, 0.025, WINDOW_SIZE)
        X.append(norm(x)); y.append(4)

        # move_down: monotone decrease
        x = np.linspace(0.9, 0.2, WINDOW_SIZE) + rng.normal(0, 0.025, WINDOW_SIZE)
        X.append(norm(x)); y.append(5)

    return X, y


# ─────────────────────────────────────────────
# Main augmentation pipeline
# ─────────────────────────────────────────────

def augment_dataset():
    print("=" * 50)
    print("  RD-03E Dataset Augmentation")
    print("=" * 50)

    # Load
    X_orig, y_orig = load_original()
    print(f"\n[Load] Original samples: {len(X_orig)}")
    for lid, lname in GESTURE_LABELS.items():
        count = np.sum(y_orig == lid)
        print(f"  {lid}:{lname:<12} = {count}")

    # Output directory
    os.makedirs(AUG_DIR, exist_ok=True)
    for lname in GESTURE_LABELS.values():
        os.makedirs(os.path.join(AUG_DIR, lname), exist_ok=True)

    # Copy originals
    X_all = list(X_orig)
    y_all = list(y_orig)

    # Per class augment up to TARGET_PER_CLASS
    for label_id in GESTURE_LABELS:
        indices = np.where(y_orig == label_id)[0]
        existing = len(indices)
        needed   = max(0, TARGET_PER_CLASS - existing)
        print(f"\n[Aug] {GESTURE_LABELS[label_id]}: {existing} → target {TARGET_PER_CLASS}  (need {needed})")

        aug_count = 0
        while aug_count < needed:
            src_idx = random.choice(indices) if len(indices) > 0 else 0
            src_x   = X_orig[src_idx] if len(indices) > 0 else np.random.rand(WINDOW_SIZE).astype(np.float32)
            new_x   = augment_sample(src_x, n_transforms=random.randint(1, 3))
            X_all.append(new_x)
            y_all.append(label_id)
            aug_count += 1

        print(f"    Added {aug_count} augmented samples")

    X_all = np.array(X_all, dtype=np.float32)
    y_all = np.array(y_all, dtype=np.int32)

    # Shuffle
    perm  = np.random.permutation(len(X_all))
    X_all = X_all[perm]
    y_all = y_all[perm]

    # Save as .npy
    np.save(os.path.join(AUG_DIR, "X_augmented.npy"), X_all)
    np.save(os.path.join(AUG_DIR, "y_augmented.npy"), y_all)

    # Also save sample CSVs for inspection
    for i in range(min(20, len(X_all))):
        lname = GESTURE_LABELS[y_all[i]]
        path  = os.path.join(AUG_DIR, lname, f"aug_{i:04d}.csv")
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["timestep", "distance_cm"])
            for t, v in enumerate(X_all[i]):
                writer.writerow([t, v])

    print(f"\n[Done] Total augmented dataset: {len(X_all)} samples")
    for lid, lname in GESTURE_LABELS.items():
        count = np.sum(y_all == lid)
        bar = '█' * (count // 10)
        print(f"  {lid}:{lname:<12} {bar} {count}")

    print(f"\nSaved → {AUG_DIR}/X_augmented.npy  ({X_all.shape})")
    print(f"Saved → {AUG_DIR}/y_augmented.npy  ({y_all.shape})")
    return X_all, y_all


if __name__ == '__main__':
    augment_dataset()
