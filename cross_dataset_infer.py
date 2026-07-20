#!/usr/bin/env python3
"""
Cross-dataset external validation of the PADS-trained encoders on WearGait-PD.
============================================================================
Runs the wrist-IMU PD encoders trained on PADS against an INDEPENDENT cohort
(WearGait-PD) to test whether the models generalise beyond their training data.

  Target dataset : WearGait-PD  (Open Access, Synapse syn52540892,
                   doi:10.7303/syn52540892 ; 100 PD + 85 age-matched controls,
                   body-worn IMUs incl. wrists, gait/walking protocol).
  Models         : the PADS encoders in this folder (cross_attn.pth,
                   self_concat.pth, self_interleave.pth, single_wrist.pth),
                   evaluated on the HC-vs-PD head only (WearGait has no DD class).

HONEST CAVEATS — read before interpreting results:
  * DOMAIN SHIFT: PADS is scripted hand/arm tasks; WearGait is gait (walking).
    Wrist IMU during gait still carries PD signal (reduced/asymmetric arm swing,
    tremor), but this is a genuinely harder, out-of-activity test. A performance
    DROP vs the PADS in-distribution 0.96 AUROC is expected and is itself a
    publishable, honest result about the limits of generalisation.
  * SENSOR CONVENTIONS: PADS = Apple Watch (accel in g, gyro in rad/s, a
    particular axis frame). WearGait uses different IMUs (units/axes/placement
    differ). Because the PADS models were trained WITHOUT input normalisation,
    they are sensitive to units and scale. Two mitigations below:
      (a) UNIT CONVERSION — convert WearGait accel->g and gyro->rad/s (config).
      (b) PER-WINDOW Z-SCORE (--normalize, ON by default here) — neutralises the
          remaining unit/scale/orientation mismatch. NOTE: normalisation is a
          no-op on PADS in-distribution (confirmed), so turning it ON for the
          cross-dataset test does not change PADS behaviour but does make the
          transfer robust to sensor differences. Try BOTH (--no-normalize too).
    Axis SIGN/orientation flips are not fixed by z-score; the single_wrist model
    (one stream) is the most robust to L/R convention and is worth trusting most.

WORKFLOW ON THE REMOTE PC:
  1. Download WearGait-PD from Synapse (free account + data-use agreement):
        pip install synapseclient
        synapse get -r syn52540892 --downloadLocation ./weargait
  2. The CONFIG below is already wired to the WearGait layout (100 Hz;
     L_Wrist_/R_Wrist_ Acc+Gyr columns; accel m/s^2 -> g; label from group folder;
     id = filename prefix; *_mat/*_matturn walkway variants skipped). Point
     --data_root at the folder holding "PD PARTICIPANTS" / "CONTROL PARTICIPANTS"
     (e.g. "./weargait/Version 1 (Cross-sectional)"). Optional sanity check:
        python cross_dataset_infer.py --inspect --data_root "<ROOT>/Version 1 (Cross-sectional)"
  3. Run BOTH the normalized and raw-units passes and compare:
        python cross_dataset_infer.py --data_root "<ROOT>/Version 1 (Cross-sectional)" --out ./crossval
        python cross_dataset_infer.py --data_root "<ROOT>/Version 1 (Cross-sectional)" --no-normalize --out ./crossval

Only depends on: torch, numpy, scipy, scikit-learn, pandas.
"""

import os
import sys
import json
import glob
import argparse
import math
from collections import defaultdict

import numpy as np

# ============================================================================
# CONFIG  —  EDIT THESE to match what `--inspect` reports for your download.
# Everything here can also be overridden on the command line.
# ============================================================================

CONFIG = {
    # --- WearGait-PD layout (Synapse syn52540892) ---
    # point --data_root at the folder that contains "PD PARTICIPANTS" /
    # "CONTROL PARTICIPANTS" (i.e. ".../Version 1 (Cross-sectional)").
    "data_root": r"./weargait/Version 1 (Cross-sectional)",

    # group folder -> HC/PD label (0 = control, 1 = PD); id = filename prefix
    "groups": {"PD PARTICIPANTS": 1, "CONTROL PARTICIPANTS": 0},
    "csv_subdir": "CSV files",
    # skip the manifest and the mat/turn walkway variants; use the plain task files
    "exclude_name_substrings": ["manifest", "_mat"],

    # wrist IMU columns (order per wrist = ax, ay, az, gx, gy, gz), sensor frame
    "left_cols":  ["L_Wrist_Acc_X", "L_Wrist_Acc_Y", "L_Wrist_Acc_Z",
                   "L_Wrist_Gyr_X", "L_Wrist_Gyr_Y", "L_Wrist_Gyr_Z"],
    "right_cols": ["R_Wrist_Acc_X", "R_Wrist_Acc_Y", "R_Wrist_Acc_Z",
                   "R_Wrist_Gyr_X", "R_Wrist_Gyr_Y", "R_Wrist_Gyr_Z"],

    # units: WearGait (Xsens/Movella) = accel m/s^2, gyro rad/s ;
    #        PADS (Apple Watch)       = accel g,     gyro rad/s.
    "acc_to_g": 1.0 / 9.80665,       # m/s^2 -> g  (0.1 Hz high-pass also kills gravity DC)
    "gyr_to_rads": 1.0,              # already rad/s

    # --- sampling / windowing (WearGait is 100 Hz, same as PADS) ---
    "src_fs": 100,
    "target_fs": 64,
    "window": 256,                   # 4 s @ 64 Hz
    "overlap": 0.5,
    "skip_seconds": 0.5,             # drop first 0.5 s of each recording (PADS did)

    # --- preprocessing toggles ---
    "apply_bandpass": True,          # 0.1-20 Hz, matches PADS
    "normalize": True,               # per-window z-score; recommended ON x-dataset

    # --- which encoders to run (files in this folder) ---
    "models": [
        {"name": "cross_attn",      "file": "cross_attn.pth",      "mode": "cross_attn"},
        {"name": "self_concat",     "file": "self_concat.pth",     "mode": "self_concat"},
        {"name": "self_interleave", "file": "self_interleave.pth", "mode": "self_interleave"},
        {"name": "single_wrist",    "file": "single_wrist.pth",    "mode": "left_only"},
    ],
}

SHARED_ARCH = dict(input_dim=6, model_dim=64, num_heads=8, num_layers=3,
                   d_ff=256, dropout=0.2, timestep=256)


# ============================================================================
# Model architecture (self-contained; identical to inference_pi / ablation)
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, resample_poly
from math import gcd


class PositionalEncoding(nn.Module):
    def __init__(self, model_dim, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, model_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :].unsqueeze(0)


class FeedForward(nn.Module):
    def __init__(self, model_dim, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(model_dim, d_ff)
        self.linear2 = nn.Linear(d_ff, model_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        residual = x
        x = self.linear1(x); x = F.relu(x); x = self.dropout(x); x = self.linear2(x)
        return self.layer_norm(x + residual)


class CrossAttention(nn.Module):
    def __init__(self, model_dim, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.cross_attention_1to2 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attention_2to1 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attention_1 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attention_2 = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cross_1 = nn.LayerNorm(model_dim); self.norm_cross_2 = nn.LayerNorm(model_dim)
        self.norm_self_1 = nn.LayerNorm(model_dim); self.norm_self_2 = nn.LayerNorm(model_dim)
        self.feed_forward_1 = FeedForward(model_dim, d_ff, dropout)
        self.feed_forward_2 = FeedForward(model_dim, d_ff, dropout)

    def forward(self, c1, c2):
        a, _ = self.cross_attention_1to2(c1, c2, c2); c1c = self.norm_cross_1(c1 + a)
        b, _ = self.cross_attention_2to1(c2, c1, c1); c2c = self.norm_cross_2(c2 + b)
        s1, _ = self.self_attention_1(c1c, c1c, c1c); c1s = self.norm_self_1(c1c + s1)
        s2, _ = self.self_attention_2(c2c, c2c, c2c); c2s = self.norm_self_2(c2c + s2)
        return self.feed_forward_1(c1s), self.feed_forward_2(c2s)


class SelfAttentionBlock(nn.Module):
    def __init__(self, model_dim, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(model_dim)
        self.ff = FeedForward(model_dim, d_ff, dropout)

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        return self.ff(self.norm(x + a))


ALL_MODES = ["cross_attn", "self_concat", "self_interleave", "left_only", "right_only"]


class AblationModel(nn.Module):
    """Same architecture as inference_pi.AblationModel (all fusion modes)."""

    def __init__(self, mode="cross_attn", input_dim=6, model_dim=64, num_heads=8,
                 num_layers=3, d_ff=256, dropout=0.2, timestep=256):
        super().__init__()
        assert mode in ALL_MODES, mode
        self.mode = mode
        self.left_projection = nn.Linear(input_dim, model_dim)
        self.right_projection = nn.Linear(input_dim, model_dim)
        pe_len = timestep * 2 if mode == "self_interleave" else timestep
        self.positional_encoding = PositionalEncoding(model_dim, max_len=pe_len)
        if mode == "self_interleave":
            self.modality_emb = nn.Parameter(torch.zeros(2, model_dim))
        if mode == "cross_attn":
            self.layers = nn.ModuleList([CrossAttention(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)])
            fusion_dim = model_dim * 2
        elif mode == "self_concat":
            self.left_layers = nn.ModuleList([SelfAttentionBlock(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)])
            self.right_layers = nn.ModuleList([SelfAttentionBlock(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)])
            fusion_dim = model_dim * 2
        else:
            self.layers = nn.ModuleList([SelfAttentionBlock(model_dim, num_heads, d_ff, dropout) for _ in range(num_layers)])
            fusion_dim = model_dim
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head_hc_vs_pd = nn.Sequential(nn.Linear(fusion_dim, model_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(model_dim, 2))
        self.head_pd_vs_dd = nn.Sequential(nn.Linear(fusion_dim, model_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(model_dim, 2))

    def _pool(self, seq):
        return self.global_pool(seq.transpose(1, 2)).squeeze(-1)

    def get_features(self, left, right):
        if self.mode == "cross_attn":
            l = self.dropout(self.positional_encoding(self.left_projection(left)))
            r = self.dropout(self.positional_encoding(self.right_projection(right)))
            for layer in self.layers:
                l, r = layer(l, r)
            return torch.cat([self._pool(l), self._pool(r)], dim=1)
        if self.mode == "self_concat":
            l = self.dropout(self.positional_encoding(self.left_projection(left)))
            r = self.dropout(self.positional_encoding(self.right_projection(right)))
            for layer in self.left_layers:
                l = layer(l)
            for layer in self.right_layers:
                r = layer(r)
            return torch.cat([self._pool(l), self._pool(r)], dim=1)
        if self.mode == "self_interleave":
            l = self.positional_encoding(self.left_projection(left)) + self.modality_emb[0]
            r = self.positional_encoding(self.right_projection(right)) + self.modality_emb[1]
            x = self.dropout(torch.cat([l, r], dim=1))
            for layer in self.layers:
                x = layer(x)
            return self._pool(x)
        wrist = left if self.mode == "left_only" else right
        proj = self.left_projection if self.mode == "left_only" else self.right_projection
        x = self.dropout(self.positional_encoding(proj(wrist)))
        for layer in self.layers:
            x = layer(x)
        return self._pool(x)

    def forward(self, left, right, device=None):
        feats = self.get_features(left, right)
        return self.head_hc_vs_pd(feats), self.head_pd_vs_dd(feats)


def load_encoder(path, mode, device):
    ck = torch.load(path, map_location=device)
    state = ck["model_state_dict"] if (isinstance(ck, dict) and "model_state_dict" in ck) else ck
    model = AblationModel(mode=mode, **SHARED_ARCH)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model


# ============================================================================
# Preprocessing — mirrors PADS training (scripts/base_model.py)
# ============================================================================

def resample_to(x, src_fs, target_fs):
    if src_fs == target_fs:
        return x
    g = gcd(int(src_fs), int(target_fs))
    return resample_poly(x, int(target_fs) // g, int(src_fs) // g, axis=0)


def bandpass(x, fs=64, lo=0.1, hi=20.0, order=5):
    nyq = 0.5 * fs
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, x, axis=0)


def zscore(win, eps=1e-6):
    # per-window, per-channel (over time) — matches strong_metrics.normalize_batch zscore
    m = win.mean(axis=0, keepdims=True)
    s = win.std(axis=0, keepdims=True)
    return (win - m) / (s + eps)


def make_windows(sig, window, overlap):
    step = max(1, int(window * (1 - overlap)))
    out = []
    for start in range(0, len(sig) - window + 1, step):
        out.append(sig[start:start + window, :])
    return out


def preprocess_stream(raw6, cfg):
    """raw6: (T, 6) in WearGait units/frame -> list of (window, 6) windows @64Hz."""
    x = np.asarray(raw6, dtype=np.float64)
    # unit conversion to PADS/Apple-Watch convention
    x[:, 0:3] *= cfg["acc_to_g"]
    x[:, 3:6] *= cfg["gyr_to_rads"]
    # drop initial transient
    skip = int(cfg["skip_seconds"] * cfg["src_fs"])
    if skip > 0 and len(x) > skip:
        x = x[skip:]
    # resample -> bandpass
    x = resample_to(x, cfg["src_fs"], cfg["target_fs"])
    if cfg["apply_bandpass"] and len(x) > 27:  # filtfilt needs > 3*(order+1) samples
        x = bandpass(x, fs=cfg["target_fs"])
    wins = make_windows(np.ascontiguousarray(x), cfg["window"], cfg["overlap"])
    if cfg["normalize"]:
        wins = [zscore(w) for w in wins]
    return wins


# ============================================================================
# Data adapter for WearGait-PD (Synapse syn52540892)
# ============================================================================

def _load_wrist_recording(path, cfg):
    """One task CSV -> (left(T,6), right(T,6)) wrist accel+gyro; NaN rows dropped."""
    import pandas as pd
    want = set(cfg["left_cols"] + cfg["right_cols"])
    try:
        d = pd.read_csv(path, usecols=lambda c: c in want)
    except Exception:
        return None
    if not want.issubset(d.columns):
        return None
    left = d[cfg["left_cols"]].to_numpy(dtype=np.float64)
    right = d[cfg["right_cols"]].to_numpy(dtype=np.float64)
    ok = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
    left, right = left[ok], right[ok]
    if len(left) < cfg["window"]:      # too short to yield a window even before resampling
        return None
    return left, right


def iter_participants(cfg):
    """Yield (participant_id, label 0/1, recordings) for WearGait-PD, where
    `recordings` is a list of (left(T,6), right(T,6)) arrays -- one per task file.

    Label = group folder ("PD PARTICIPANTS"->1, "CONTROL PARTICIPANTS"->0).
    Participant id = filename prefix (e.g. nls002, hc100). Only the plain task
    recordings are used; the manifest and *_mat / *_matturn (walkway) variants
    are skipped via cfg['exclude_name_substrings'].
    """
    root = cfg["data_root"]
    excl = [s.lower() for s in cfg["exclude_name_substrings"]]
    for group_folder, label in cfg["groups"].items():
        cdir = os.path.join(root, group_folder, cfg["csv_subdir"])
        if not os.path.isdir(cdir):
            print(f"[warn] missing folder: {cdir}")
            continue
        files = [f for f in glob.glob(os.path.join(cdir, "*.csv"))
                 if not any(s in os.path.basename(f).lower() for s in excl)]
        by_pid = defaultdict(list)
        for f in files:
            pid = os.path.basename(f).split("_")[0].lower()
            by_pid[pid].append(f)
        for pid, flist in sorted(by_pid.items()):
            recs = [r for r in (_load_wrist_recording(f, cfg) for f in sorted(flist))
                    if r is not None]
            if recs:
                yield pid, label, recs


# ============================================================================
# Inspect mode — helps configure the adapter to the actual download
# ============================================================================

def inspect(cfg):
    root = cfg["data_root"]
    print(f"Inspecting {os.path.abspath(root)}\n" + "=" * 70)
    exts = defaultdict(int)
    samples = {"csv": None, "mat": None}
    n = 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            ext = os.path.splitext(fn)[1].lower()
            exts[ext] += 1
            n += 1
            if ext == ".csv" and samples["csv"] is None:
                samples["csv"] = os.path.join(dp, fn)
            if ext == ".mat" and samples["mat"] is None:
                samples["mat"] = os.path.join(dp, fn)
    print("file counts by extension:", dict(exts))
    print(f"total files: {n}")
    top = sorted({os.path.relpath(os.path.join(dp), root).split(os.sep)[0]
                  for dp, _, fns in os.walk(root) if fns})[:15]
    print(f"top-level entries (participants?): {top}")
    if samples["csv"]:
        import pandas as pd
        print(f"\n--- sample CSV: {samples['csv']} ---")
        d = pd.read_csv(samples["csv"], nrows=5)
        print("columns:", list(d.columns))
        print(d.head(3).to_string())
        if len(d.columns) and any("time" in c.lower() or "stamp" in c.lower() for c in d.columns):
            print("  (a time/timestamp column is present -> use it to confirm src_fs)")
    if samples["mat"]:
        from scipy.io import loadmat
        print(f"\n--- sample MAT: {samples['mat']} ---")
        d = loadmat(samples["mat"])
        for k, v in d.items():
            if not k.startswith("__"):
                print(f"  var '{k}': shape={getattr(v, 'shape', '?')} dtype={getattr(v, 'dtype', '?')}")
    print("\nNext: set CONFIG (left/right_wrist_key, acc_cols/gyr_cols or mat vars,"
          " src_fs, acc_to_g, gyr_to_rads, labels_csv columns) to match the above.")


# ============================================================================
# Evaluation
# ============================================================================

@torch.no_grad()
def evaluate_model(model, cfg, device):
    """Return per-window and per-participant P(PD) + labels for the HC-vs-PD head."""
    win_p, win_y = [], []
    pat_p, pat_y, pat_id = [], [], []
    n_part = 0
    for pid, label, recs in iter_participants(cfg):
        probs = []  # pool windows across all of this participant's task recordings
        for left, right in recs:
            lw = preprocess_stream(left, cfg)
            rw = preprocess_stream(right, cfg)
            m = min(len(lw), len(rw))
            for i in range(0, m, 64):  # batch windows
                lb = torch.FloatTensor(np.stack(lw[i:i + 64])).to(device)
                rb = torch.FloatTensor(np.stack(rw[i:i + 64])).to(device)
                hc_logits, _ = model(lb, rb, device)
                p = F.softmax(hc_logits, dim=1)[:, 1].cpu().numpy()  # P(class1 = PD)
                probs.extend(p.tolist())
        if not probs:
            continue
        win_p.extend(probs); win_y.extend([label] * len(probs))
        pat_p.append(float(np.mean(probs))); pat_y.append(label); pat_id.append(pid)
        n_part += 1
    return dict(win_p=np.array(win_p), win_y=np.array(win_y),
                pat_p=np.array(pat_p), pat_y=np.array(pat_y), pat_id=pat_id, n_part=n_part)


def metrics(y, p):
    from sklearn.metrics import roc_auc_score, accuracy_score
    y = np.asarray(y); p = np.asarray(p)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}
    if len(np.unique(y)) < 2:
        out.update(auroc=float("nan"), acc=float("nan"), sens=float("nan"), spec=float("nan"))
        return out
    out["auroc"] = float(roc_auc_score(y, p))
    pred = (p >= 0.5).astype(int)
    out["acc"] = float(accuracy_score(y, pred))
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    out["sens"] = tp / (tp + fn) if (tp + fn) else float("nan")
    out["spec"] = tn / (tn + fp) if (tn + fp) else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description="Cross-dataset PD external validation (WearGait-PD).")
    ap.add_argument("--inspect", action="store_true", help="print dataset layout and exit")
    ap.add_argument("--data_root", default=None,
                    help='folder containing "PD PARTICIPANTS" / "CONTROL PARTICIPANTS"')
    ap.add_argument("--out", default="crossval_results")
    ap.add_argument("--src_fs", type=float, default=None, help="override sampling rate (default 100)")
    ap.add_argument("--normalize", dest="normalize", action="store_true", default=None)
    ap.add_argument("--no-normalize", dest="normalize", action="store_false")
    args = ap.parse_args()

    cfg = dict(CONFIG)
    if args.data_root: cfg["data_root"] = args.data_root
    if args.src_fs: cfg["src_fs"] = args.src_fs
    if args.normalize is not None: cfg["normalize"] = args.normalize

    if args.inspect:
        inspect(cfg)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.out, exist_ok=True)
    print("=" * 72)
    print(f"Cross-dataset external validation  |  device={device}  |  normalize={cfg['normalize']}")
    print(f"data_root={cfg['data_root']}  src_fs={cfg['src_fs']}Hz -> {cfg['target_fs']}Hz")
    print("=" * 72)

    summary = {}
    for spec in cfg["models"]:
        path = os.path.join(here, spec["file"])
        if not os.path.exists(path):
            print(f"[skip] {spec['name']}: {spec['file']} not found"); continue
        model = load_encoder(path, spec["mode"], device)
        res = evaluate_model(model, cfg, device)
        win_m = metrics(res["win_y"], res["win_p"])
        pat_m = metrics(res["pat_y"], res["pat_p"])
        summary[spec["name"]] = {"mode": spec["mode"], "n_participants": res["n_part"],
                                 "window_level": win_m, "patient_level": pat_m}
        print(f"\n### {spec['name']}  ({res['n_part']} participants)")
        print(f"  window : AUROC {win_m['auroc']:.3f}  acc {win_m['acc']:.3f}  "
              f"sens {win_m['sens']:.3f}  spec {win_m['spec']:.3f}  (n={win_m['n']})")
        print(f"  patient: AUROC {pat_m['auroc']:.3f}  acc {pat_m['acc']:.3f}  "
              f"sens {pat_m['sens']:.3f}  spec {pat_m['spec']:.3f}  (n={pat_m['n']})")
        # save per-participant probabilities for later ROC plots / calibration
        np.savez(os.path.join(args.out, f"{spec['name']}_preds.npz"),
                 pat_p=res["pat_p"], pat_y=res["pat_y"], pat_id=np.array(res["pat_id"]))

    tag = "norm" if cfg["normalize"] else "raw"
    with open(os.path.join(args.out, f"crossval_summary_{tag}.json"), "w") as f:
        json.dump({"config": {k: cfg[k] for k in
                              ("data_root", "src_fs", "target_fs", "normalize",
                               "apply_bandpass", "acc_to_g", "gyr_to_rads")},
                   "results": summary}, f, indent=2)
    print(f"\n[saved] {os.path.join(args.out, f'crossval_summary_{tag}.json')}")
    print("\nReminder: run BOTH --normalize and --no-normalize; trust single_wrist most "
          "(robust to L/R sensor convention); a drop from PADS 0.96 AUROC is expected "
          "under gait-vs-hand-task domain shift and is an honest result.")


if __name__ == "__main__":
    main()
