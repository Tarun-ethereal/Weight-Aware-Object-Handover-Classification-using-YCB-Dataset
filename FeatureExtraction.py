"""
FeatureExtraction.py
--------------------
Computes a rich feature vector from a single role's (giver or taker)
smoothed time series.

Input  shape: (T, 21)  — T timesteps, 3 body parts × 7 channels (x,y,z,q0–q3)
Output shape: (n_features,)  — flat feature vector per handover

Feature groups per body-part × channel combination:
  Position stats : max, min, range, mean, std, RMS, skew, kurt, n_peaks
  Velocity       : max |v|, mean |v|, std |v|
  Acceleration   : max |a|, mean |a|
  Angular vel    : (quaternion diff) max, mean  — for q0–q3 channels only

With 3 body parts × 7 channels × ~13 stats = ~273 features per role.
For combined giver+taker: 546 features.
"""

import numpy as np
from scipy.signal import find_peaks, butter, filtfilt
from scipy.stats import skew, kurtosis


# ── Low-pass filter ──────────────────────────────────────────────────────────
def butter_lowpass(data: np.ndarray,
                   cutoff: float = 5.0,
                   fs: float = 120.0,
                   order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter applied column-wise."""
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low", analog=False)
    out = np.zeros_like(data, dtype=float)
    for i in range(data.shape[1]):
        out[:, i] = filtfilt(b, a, data[:, i])
    return out


# ── Clip to active window ────────────────────────────────────────────────────
def clip_to_active(data: np.ndarray,
                   xyz_cols: list[int] = [0, 1, 2],
                   dt: float = 1 / 120,
                   min_clip: int = 200) -> np.ndarray:
    """
    Trim the time series to start when the hand begins moving upward
    (positive vertical velocity), replicating the giver logic from
    DataProcessing.py for both roles.

    Returns the clipped array (variable length — pad later if needed).
    """
    xyz = data[:, xyz_cols].T            # (3, T)
    diff = np.diff(xyz, axis=1)
    v_y = diff[1] / dt                  # vertical velocity
    v   = np.linalg.norm(diff, axis=0) / dt

    moving = np.where(v_y > 0)[0]
    try:
        start = moving[0]
    except IndexError:
        max_v = np.max(v) if v.max() > 0 else 1.0
        idx = np.where(v > 0.05 * max_v)[0]
        start = idx[0] if len(idx) else min_clip

    clipped = data[start:]
    return clipped if clipped.shape[0] >= min_clip else data[min_clip:]


# ── Per-column stats ─────────────────────────────────────────────────────────
def _col_features(col: np.ndarray, dt: float = 1 / 120) -> np.ndarray:
    """
    Returns a flat vector of features for one time-series column.
    14 features total:
      max, min, range, mean, std, RMS, skew, kurt, n_peaks,
      vel_max, vel_mean, vel_std, acc_max, acc_mean
    """
    col = col.astype(float)

    # Position stats
    f_max   = float(np.max(col))
    f_min   = float(np.min(col))
    f_range = f_max - f_min
    f_mean  = float(np.mean(col))
    f_std   = float(np.std(col))
    f_rms   = float(np.sqrt(np.mean(col ** 2)))
    f_skew  = float(skew(col))
    f_kurt  = float(kurtosis(col))
    n_peaks = float(len(find_peaks(col)[0]))

    # Velocity (finite difference)
    vel = np.diff(col) / dt
    vel_max  = float(np.max(np.abs(vel)))
    vel_mean = float(np.mean(np.abs(vel)))
    vel_std  = float(np.std(vel))

    # Acceleration
    acc = np.diff(vel) / dt
    acc_max  = float(np.max(np.abs(acc)))
    acc_mean = float(np.mean(np.abs(acc)))

    return np.array([
        f_max, f_min, f_range, f_mean, f_std, f_rms,
        f_skew, f_kurt, n_peaks,
        vel_max, vel_mean, vel_std,
        acc_max, acc_mean,
    ])


def _quat_angular_vel(q_block: np.ndarray, dt: float = 1 / 120) -> np.ndarray:
    """
    Approximate angular velocity magnitude from quaternion differences.
    q_block : (T, 4)
    Returns : (T-1,) angular speed in rad/s
    """
    # Ensure unit quaternions
    norms = np.linalg.norm(q_block, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    q = q_block / norms

    # Relative rotation: q_rel = q[t]* ⊗ q[t+1]
    q0 = q[:-1]
    q1 = q[1:]
    # Conjugate of q0
    q0c = q0 * np.array([1, -1, -1, -1])
    # Quaternion product q0c ⊗ q1
    w0, x0, y0, z0 = q0c[:, 0], q0c[:, 1], q0c[:, 2], q0c[:, 3]
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    rel_w = w0*w1 - x0*x1 - y0*y1 - z0*z1
    rel_w = np.clip(rel_w, -1.0, 1.0)
    omega = 2.0 * np.arccos(np.abs(rel_w)) / dt
    return omega


# ── Main entry point ─────────────────────────────────────────────────────────
def extract_features(
    df_raw,                         # pd.DataFrame (T, 21) or np.ndarray
    n_body_parts: int = 3,
    dt: float = 1 / 120,
    smooth: bool = True,
    clip: bool = True,
) -> np.ndarray:
    """
    Full feature pipeline for one role (giver or taker).

    Parameters
    ----------
    df_raw       : DataFrame or ndarray of shape (T, 21).
                   Column order: bp0_x, bp0_y, bp0_z, bp0_q0…bp0_q3,
                                 bp1_x, …, bp2_q3
    n_body_parts : number of body parts (default 3)
    dt           : sampling interval (1/120 s)
    smooth       : apply Butterworth filter
    clip         : clip to active motion window

    Returns
    -------
    np.ndarray of shape (n_features,)
    """
    data = np.array(df_raw, dtype=float)
    n_channels = 7          # x, y, z, q0, q1, q2, q3
    xyz_cols_bp0 = [0, 1, 2]   # first body part's xyz

    if smooth:
        data = butter_lowpass(data, cutoff=5.0, fs=1/dt)
    if clip:
        data = clip_to_active(data, xyz_cols=xyz_cols_bp0, dt=dt)

    all_feats = []

    for bp in range(n_body_parts):
        offset = bp * n_channels
        xyz  = data[:, offset:offset+3]          # (T, 3)
        quat = data[:, offset+3:offset+7]        # (T, 4)

        # XYZ column features
        for col_idx in range(3):
            all_feats.append(_col_features(xyz[:, col_idx], dt))

        # Quaternion column features
        for col_idx in range(4):
            all_feats.append(_col_features(quat[:, col_idx], dt))

        # Angular velocity summary (2 extra features per body part)
        omega = _quat_angular_vel(quat, dt)
        all_feats.append(np.array([np.max(omega), np.mean(omega)]))

    return np.concatenate(all_feats)


# ── Batch version ────────────────────────────────────────────────────────────
def extract_features_batch(
    data_dict: dict,
    label_dict: dict,
    n_body_parts: int = 3,
    dt: float = 1 / 120,
    smooth: bool = True,
    clip: bool = True,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Runs extract_features on every entry of data_dict.

    Returns
    -------
    X      : (N, n_features)
    y      : (N,)  weights in grams
    keys   : list of dict keys (for cross-validation splits)
    """
    X, y, keys = [], [], []
    for key in data_dict:
        if key not in label_dict:
            continue
        try:
            feat = extract_features(
                data_dict[key],
                n_body_parts=n_body_parts,
                dt=dt,
                smooth=smooth,
                clip=clip,
            )
            X.append(feat)
            y.append(label_dict[key])
            keys.append(key)
        except Exception as e:
            print(f"[WARN] Skipping {key}: {e}")

    return np.array(X), np.array(y), keys


# ── Combine giver + taker features ──────────────────────────────────────────
def combine_features(X_giver: np.ndarray, X_taker: np.ndarray) -> np.ndarray:
    """
    Horizontally concatenates matched giver and taker feature matrices.
    Both must have the same number of rows (same set of handovers, same order).
    """
    assert X_giver.shape[0] == X_taker.shape[0], \
        "Giver and taker must have equal number of samples."
    return np.hstack([X_giver, X_taker])


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    T = 901
    fake = np.random.randn(T, 21)
    feat = extract_features(fake)
    print("Feature vector length:", len(feat))
    # Expected: 3 body_parts × (7 channels × 14 stats + 2 angular) = 3×(98+2) = 300
