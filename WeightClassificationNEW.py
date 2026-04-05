"""
WeightClassification.py  (v2 — full model suite)
-------------------------------------------------
Models:
  Classical (hand-crafted features):
    SVM-RBF, Random Forest, XGBoost, LightGBM, k-NN

  Deep learning (raw padded time series, requires PyTorch):
    1D-CNN, LSTM-Attention

Usage:
  python WeightClassification.py --dataset YCB-Handovers --task 3class
  python WeightClassification.py --dataset YCB-Handovers --task 2class --no-dl
  python WeightClassification.py --dataset YCB-Handovers --task 3class --reverse
"""

import argparse
import copy
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from ProcessDataset_YCB      import READ_DATASET_YCB
from FeatureExtraction        import extract_features_batch, combine_features
from DataProcessing_Extended  import (weights_to_2class, weights_to_3class,
                                      lopo_splits, normalise_train_test)

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("[INFO] xgboost not found — pip install xgboost")

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False
    print("[INFO] lightgbm not found — pip install lightgbm")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    print("[INFO] PyTorch not found — pip install torch")

import warnings
warnings.filterwarnings("ignore")
# ═══════════════════════════════════════════════════════════════════════════════
# Deep learning models
# ═══════════════════════════════════════════════════════════════════════════════

class CNN1D(nn.Module):
    """Multi-scale 1-D CNN for time-series classification."""
    def __init__(self, in_ch, n_classes):
        super().__init__()
        # Three parallel convolution branches at different scales
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.GELU())
        self.branch7 = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.GELU())
        self.branch15 = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64), nn.GELU())
        # Merge and deep process
        self.deep = nn.Sequential(
            nn.Conv1d(192, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(32, n_classes))

    def forward(self, x):   # x: (B, C, T)
        x = torch.cat([self.branch3(x), self.branch7(x), self.branch15(x)], dim=1)
        return self.head(self.deep(x))


class LSTMAttention(nn.Module):
    """Bidirectional LSTM with additive self-attention pooling."""
    def __init__(self, in_features, n_classes, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(in_features, hidden, num_layers=2,
                            batch_first=True, bidirectional=True,
                            dropout=0.3)
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes))

    def forward(self, x):   # x: (B, T, C)
        out, _ = self.lstm(x)           # (B, T, 2H)
        w = torch.softmax(self.attn(out), dim=1)   # (B, T, 1)
        ctx = (w * out).sum(dim=1)      # (B, 2H)
        return self.head(ctx)


# ── Training loop ─────────────────────────────────────────────────────────────
def _train_torch(model, X_tr, y_tr, X_te, y_te,
                 epochs=40, batch=16, lr=3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                      torch.tensor(y_tr, dtype=torch.long)),
        batch_size=batch, shuffle=True, drop_last=False)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_te, dtype=torch.float32).to(device))
        preds = preds.cpu().argmax(1).numpy()
    return preds


# ── Pad sequences ─────────────────────────────────────────────────────────────
def _pad_sequences(data_dict, keys, target_len=600):
    """Returns ndarray (N, C, T) ordered by keys list."""
    n_ch = data_dict[keys[0]].shape[1]
    X = np.zeros((len(keys), n_ch, target_len), dtype=np.float32)
    for i, k in enumerate(keys):
        arr = np.array(data_dict[k], dtype=np.float32)
        T = min(arr.shape[0], target_len)
        X[i, :, :T] = arr[:T].T
    return X


# ═══════════════════════════════════════════════════════════════════════════════
# Classical model helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _eval_sklearn(clf, X_tr, y_tr, X_te, y_te):
    clf.fit(X_tr, y_tr)
    p = clf.predict(X_te)
    return accuracy_score(y_te, p), f1_score(y_te, p, average="macro", zero_division=0)


# ═══════════════════════════════════════════════════════════════════════════════
# LOPOCV runner
# ═══════════════════════════════════════════════════════════════════════════════

def run_lopocv(X_feat, y_raw, keys, label_fn, cond_name,
               giver_raw=None, taker_raw=None, role="giver",
               use_dl=True, n_classes=3):
    """
    Runs LOPOCV for all models under one experimental condition.
    X_feat  : (N, F) hand-crafted features
    role    : "giver", "taker", or "combined" — used to select raw sequences
    """
    y = label_fn(y_raw)
    rows = []
    pair_ids = np.array([k[0] for k in keys])

    # Pre-build padded sequences for deep models
    if use_dl and TORCH_OK:
        g_seq = _pad_sequences(giver_raw, keys) if giver_raw else None
        t_seq = _pad_sequences(taker_raw, keys) if taker_raw else None
        if role == "giver":
            seq = g_seq
        elif role == "taker":
            seq = t_seq
        else:  # combined
            seq = np.concatenate([g_seq, t_seq], axis=1) if (g_seq is not None and t_seq is not None) else None
    else:
        seq = None

    for X_tr, X_te, y_tr, y_te, pair in lopo_splits(X_feat, y, keys):
        X_tr_n, X_te_n = normalise_train_test(X_tr, X_te)

        # Build classifiers fresh each fold
        models = {
            "SVM-RBF": SVC(kernel="rbf", C=10, gamma="scale",
                           class_weight="balanced", probability=False),
            "RandomForest": RandomForestClassifier(300, class_weight="balanced",
                                                    random_state=42, n_jobs=-1),
            "k-NN": KNeighborsClassifier(n_neighbors=7, metric="euclidean",
                                         weights="distance", n_jobs=-1),
        }
        if XGB_OK:
            w = len(y_tr) / (n_classes * np.bincount(y_tr, minlength=n_classes).clip(1))
            sample_w = np.array([w[c] for c in y_tr])
            models["XGBoost"] = xgb.XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                use_label_encoder=False, eval_metric="mlogloss",
                random_state=42, n_jobs=-1, verbosity=0)
        if LGB_OK:
            models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.05, num_leaves=63,
                subsample=0.8, colsample_bytree=0.8,
                class_weight="balanced", random_state=42,
                n_jobs=-1, verbose=-1)

        for name, clf in models.items():
            try:
                if name == "XGBoost":
                    clf.fit(X_tr_n, y_tr, sample_weight=sample_w)
                    p = clf.predict(X_te_n)
                    acc = accuracy_score(y_te, p)
                    f1  = f1_score(y_te, p, average="macro", zero_division=0)
                else:
                    acc, f1 = _eval_sklearn(clf, X_tr_n, y_tr, X_te_n, y_te)
            except Exception as e:
                print(f"  [WARN] {name} failed: {e}")
                continue

            print(f"  [{cond_name}] {name:14s} | pair {pair} | acc={acc:.3f}  f1={f1:.3f}")
            rows.append(dict(condition=cond_name, classifier=name,
                             left_out_pair=pair, accuracy=acc, macro_f1=f1))

        # Deep models
        if seq is not None and TORCH_OK:
            te_mask = pair_ids == pair
            tr_mask = ~te_mask
            s_tr, s_te = seq[tr_mask], seq[te_mask]
            y_tr_dl, y_te_dl = y[tr_mask], y[te_mask]

            # Normalise per-channel across time axis
            mu = s_tr.mean(axis=(0, 2), keepdims=True)
            sd = s_tr.std(axis=(0, 2), keepdims=True) + 1e-8
            s_tr_n = (s_tr - mu) / sd
            s_te_n = (s_te - mu) / sd

            in_ch = s_tr_n.shape[1]

            for dl_name, ModelClass, kwargs in [
                ("1D-CNN",         CNN1D,          dict(in_ch=in_ch, n_classes=n_classes)),
                ("LSTM-Attention", LSTMAttention,  dict(in_features=in_ch, n_classes=n_classes)),
            ]:
                try:
                    model = ModelClass(**kwargs)
                    # LSTM expects (B, T, C)
                    tr_input = s_tr_n.transpose(0,2,1) if "LSTM" in dl_name else s_tr_n
                    te_input = s_te_n.transpose(0,2,1) if "LSTM" in dl_name else s_te_n
                    p = _train_torch(model, tr_input, y_tr_dl, te_input, y_te_dl)
                    acc = accuracy_score(y_te_dl, p)
                    f1  = f1_score(y_te_dl, p, average="macro", zero_division=0)
                    print(f"  [{cond_name}] {dl_name:14s} | pair {pair} | acc={acc:.3f}  f1={f1:.3f}")
                    rows.append(dict(condition=cond_name, classifier=dl_name,
                                     left_out_pair=pair, accuracy=acc, macro_f1=f1))
                except Exception as e:
                    print(f"  [WARN] {dl_name} failed: {e}")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="YCB-Handovers")
    parser.add_argument("--task",    default="3class", choices=["2class","3class"])
    parser.add_argument("--pairs",   default="1,2,3,4,5,6")
    parser.add_argument("--reverse", action="store_true",
                        help="Include reverse handovers")
    parser.add_argument("--no-dl",   action="store_true",
                        help="Skip deep learning models")
    args = parser.parse_args()

    pair_list = [int(p) for p in args.pairs.split(",")]
    use_dl    = not args.no_dl

    # ── Load ──────────────────────────────────────────────────────────────────
    print("Loading dataset…")
    giver_raw, taker_raw, label_raw = READ_DATASET_YCB(
        dataset_folder=args.dataset,
        pairs=pair_list,
        include_reverse=args.reverse)

    common = sorted(set(giver_raw) & set(taker_raw) & set(label_raw))
    giver_raw = {k: giver_raw[k] for k in common}
    taker_raw = {k: taker_raw[k] for k in common}
    label_raw = {k: label_raw[k] for k in common}

    # ── Feature extraction ────────────────────────────────────────────────────
    print("Extracting giver features…")
    X_g, y_g, keys = extract_features_batch(giver_raw, label_raw)

    print("Extracting taker features…")
    X_t, y_t, _    = extract_features_batch(taker_raw, label_raw)

    X_c = combine_features(X_g, X_t)
    y   = y_g

    # ── Label fn ──────────────────────────────────────────────────────────────
    # if args.task == "2class":
    #     label_fn  = lambda w: weights_to_2class(w, 500.0)
    #     n_classes = 2
    # else:
    #     label_fn  = lambda w: weights_to_3class(w, 300.0, 1000.0)
    #     n_classes = 3

    # _ = label_fn(y)   # print distribution once
    if args.task == "2class":
        label_fn  = lambda w: weights_to_2class(w, 1000.0)
        n_classes = 2
    else:
        label_fn  = lambda w: weights_to_3class(w, 100.0, 950.0)
        n_classes = 3

    _ = label_fn(y)   # print distribution

    # ── Run conditions ────────────────────────────────────────────────────────
    all_results = []

    print("\n=== Condition A: Giver only ===")
    all_results.append(run_lopocv(
        X_g, y, keys, label_fn, "Giver only",
        giver_raw=giver_raw, taker_raw=None, role="giver",
        use_dl=use_dl, n_classes=n_classes))

    print("\n=== Condition B: Taker only ===")
    all_results.append(run_lopocv(
        X_t, y, keys, label_fn, "Taker only",
        giver_raw=None, taker_raw=taker_raw, role="taker",
        use_dl=use_dl, n_classes=n_classes))

    print("\n=== Condition C: Combined ===")
    all_results.append(run_lopocv(
        X_c, y, keys, label_fn, "Combined",
        giver_raw=giver_raw, taker_raw=taker_raw, role="combined",
        use_dl=use_dl, n_classes=n_classes))

    # ── Summary ───────────────────────────────────────────────────────────────
    df = pd.concat(all_results, ignore_index=True)
    summary = (df.groupby(["condition","classifier"])[["accuracy","macro_f1"]]
                 .agg(["mean","std"]).round(4))

    print("\n\n══════ RESULTS SUMMARY ══════")
    print(summary.to_string())

    df.to_csv("lopocv_raw_results.csv", index=False)
    summary.to_csv("lopocv_summary.csv")
    print("\nSaved lopocv_raw_results.csv and lopocv_summary.csv")


if __name__ == "__main__":
    main()
