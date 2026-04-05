"""
ProcessDataset_YCB.py  (v5 - separate giver/taker hand parts for pair 4)
"""

import os
import re
import pandas as pd
import numpy as np
from typing import Optional

LABEL_WEIGHTS: dict = {
    "MS": 8,   "M": 118,  "W": 242,  "MB": 600,  "CB": 1131,
    "R": 40,   "J": 190,  "MC": 374, "HD": 874,  "SB": 1020, "E": 1450,
    "LM": 55,  "SC": 149, "P": 202,  "SBX": 410, "H": 728,   "SK": 1300,
    "pitcherC": 2060, "pitcherNC": 2060, "cupC": 8, "cupNC": 48,
    "SP": 15,  "B": 95,   "C": 183,  "CC": 514,  "WB": 608,  "BW": 925,
    "HWNC": 2060, "HWC": 2060, "LWNC": 8, "LWC": 48,
}

FIXED_WEIGHT_CONDITIONS: dict = {
    "pitcherC":  2060,
    "pitcherNC": 2060,
    "cupC":      8,
    "cupNC":     48,
}

ALL_CONDITIONS = [
    "basket1", "basket2", "basket3", "basket4", "cupNC", "pitcherNC","pitcherC","cupC"
]

RIGHT_HAND_PARTS = ["RHand", "RFArm", "RUArm"]
LEFT_HAND_PARTS  = ["LHand", "LFArm", "LUArm"]
COL_NAMES = ["x", "y", "z", "q0", "q1", "q2", "q3"]


def _handover_num(name: str) -> Optional[int]:
    m = re.search(r"handover_?(\d+)", name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _read_label_map(direction_folder: str) -> dict:
    """
    One-column CSV: row 0 = handover_1, row 1 = handover_2, ...
    Returns {1-based handover number: weight grams}
    """
    path = os.path.join(direction_folder, "label_handovers.csv")
    if not os.path.isfile(path):
        return {}
    label_map = {}
    try:
        df = pd.read_csv(path, header=None)
        for idx, raw in enumerate(df.iloc[:, 0]):
            raw = str(raw).strip()
            try:
                weight = float(raw)
            except ValueError:
                if raw in LABEL_WEIGHTS:
                    weight = float(LABEL_WEIGHTS[raw])
                else:
                    continue
            label_map[idx + 1] = weight
    except Exception as e:
        print(f"[WARN] Label file error {path}: {e}")
    return label_map


def _read_pose_csv(path: str, start: int, end: int) -> Optional[pd.DataFrame]:
    """
    Reads a pose CSV, auto-detecting whether it has a header row.
    Returns DataFrame with columns [x, y, z, q0, q1, q2, q3].
    """
    try:
        first = pd.read_csv(path, header=None, nrows=1).iloc[0, 0]
        try:
            float(str(first).strip())
            has_header = False
        except ValueError:
            has_header = True

        df = pd.read_csv(path, header=(0 if has_header else None))
        df = df.iloc[start:end, :7].reset_index(drop=True)
        df.columns = COL_NAMES[:df.shape[1]]
        df = df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
        return df
    except Exception as e:
        print(f"[WARN] {path}: {e}")
        return None


def _load_role(handover_dir: str, role: str, body_parts: list,
               start: int, end: int) -> Optional[pd.DataFrame]:
    dfs = []
    for part in body_parts:
        path = os.path.join(handover_dir, f"{role}_{part}_pose.csv")
        if not os.path.isfile(path):
            return None
        df = _read_pose_csv(path, start, end)
        if df is None:
            return None
        df.columns = [f"{role}_{part}_{c}" for c in df.columns]
        dfs.append(df)
    return pd.concat(dfs, axis=1).reset_index(drop=True)


def READ_DATASET_YCB(
    dataset_folder: str = "YCB-Handovers",
    pairs: list = [1, 2, 3, 4, 5, 6],
    conditions: list = None,
    include_reverse: bool = False,
    start: int = 250,
    end: int = 600,
    right_hand_parts: list = None,
    left_hand_parts: list = None,
    left_handed_pairs: list = [4],
):
    if conditions is None:
        conditions = ALL_CONDITIONS
    if right_hand_parts is None:
        right_hand_parts = RIGHT_HAND_PARTS
    if left_hand_parts is None:
        left_hand_parts = LEFT_HAND_PARTS

    giver_data, taker_data, label_data = {}, {}, {}
    directions = ["forward_handovers"]
    if include_reverse:
        directions.append("reverse_handovers")

    for pair_id in pairs:
        pair_dir = os.path.join(dataset_folder, f"pair{pair_id}")
        if not os.path.isdir(pair_dir):
            print(f"[WARN] {pair_dir} not found.")
            continue

        for cond in conditions:
            cond_dir = os.path.join(pair_dir, cond)
            if not os.path.isdir(cond_dir):
                continue

            fixed_weight = FIXED_WEIGHT_CONDITIONS.get(cond, None)

            for direction in directions:
                dir_path = os.path.join(cond_dir, direction)
                if not os.path.isdir(dir_path):
                    continue

                # Separate hand parts for giver and taker
                # Pair 4 is left-right handed so roles use different hands
                if pair_id in left_handed_pairs:
                    if direction == "forward_handovers":
                        # Left-handed person is giver, right-handed is taker
                        giver_parts = left_hand_parts
                        taker_parts = right_hand_parts
                    else:
                        # Right-handed person is giver, left-handed is taker
                        giver_parts = right_hand_parts
                        taker_parts = left_hand_parts
                else:
                    # All other pairs are right-right handed
                    giver_parts = right_hand_parts
                    taker_parts = right_hand_parts

                label_map = {} if fixed_weight is not None else _read_label_map(dir_path)

                handover_dirs = sorted(
                    [e for e in os.scandir(dir_path) if e.is_dir()],
                    key=lambda e: (_handover_num(e.name) or 999)
                )

                for entry in handover_dirs:
                    h_num = _handover_num(entry.name)
                    if h_num is None:
                        continue

                    if fixed_weight is not None:
                        weight = fixed_weight
                    else:
                        weight = label_map.get(h_num)
                        if weight is None:
                            continue

                    g_df = _load_role(entry.path, "giver", giver_parts, start, end)
                    t_df = _load_role(entry.path, "taker", taker_parts, start, end)

                    if g_df is None or t_df is None:
                        continue

                    key = (pair_id, cond, direction, h_num - 1)
                    giver_data[key] = g_df
                    taker_data[key] = t_df
                    label_data[key] = float(weight)

    print(f"Loaded {len(giver_data)} handovers from pairs {pairs}.")
    return giver_data, taker_data, label_data


if __name__ == "__main__":
    import sys
    g, t, l = READ_DATASET_YCB(dataset_folder="YCB-Handovers", pairs=[1, 2, 3, 4,5, 6])

    if len(g) == 0:
        print("[ERROR] 0 handovers loaded.")
        sys.exit(1)

    sample_key = next(iter(g))
    print(f"Sample key    : {sample_key}")
    print(f"Giver shape   : {g[sample_key].shape}")
    print(f"Taker shape   : {t[sample_key].shape}")
    print(f"Weight (g)    : {l[sample_key]}")
    print(f"Giver cols    : {list(g[sample_key].columns)}")
    print(f"Taker cols    : {list(t[sample_key].columns)}")
    print(f"Any NaN?      : {g[sample_key].isna().any().any()}")
    print(f"Unique weights: {sorted(set(l.values()))}")
    print(f"Total         : {len(g)} handovers")