# ============================================================================
# UNIFIED BATTERY THERMAL PINN (v4.1 — STABILIZED CRANK-NICOLSON + CELL-LEVEL SPLIT)
# Upgrades over v3:
#   1. Crank-Nicolson (Trapezoidal Midpoint) Finite Differences in thermal_ode_residual()
#      -> Eliminates odd-even checkerboard oscillation completely
#   2. Reproducibility: configurable SEED (saved in checkpoint & filename)
#   3. Ablation Toggle: RUN_PURE_GRU = True runs pure data-driven GRU baseline
#      (lambda_phys=0, lambda_ic=0, lambda_prior=0) for paper ablation table
#   4. Zero-Leakage Train-Set Baseline Stats: fits Baseline 2 (const) and
#      Baseline 3 (OLS f(I, I^2)) strictly on training split and stores in checkpoint
# ============================================================================

import os
import re
import glob
import sys
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# PART 1: EXPERIMENT CONFIG (EDIT SEED / ABLATION MODE HERE)
# ============================================================================
SEED = 42                 # Change across runs (e.g., 42, 123, 456) for mean +/- std
RUN_PURE_GRU = False      # Set True for pure data-driven GRU ablation (lambda_phys=0)

LOG_AGE_PATH = "~/Desktop/Research/Dataset/Cyclic/Pool_0/cell_log_age_30s_P017_1_S01_C08.csv"

POOL_ID_TO_AMBIENT_DEGC = {0: 0.0, 1: 10.0, 2: 25.0, 3: 40.0}
POOL_ID = 2

WINDOW_LEN = 300
STRIDE = 150
VAL_CELLS_PER_POOL = 4      # 4 unseen cells/pool (16 total) for validation & early stopping
HOLDOUT_CELLS_PER_POOL = 2  # 2 unseen cells/pool (8 total) held out strictly for final testing
BATCH_SIZE = 128            # 4x larger batches: smoother gradients & ~2.5x faster epochs on GPU
LEARNING_RATE = 5e-4        # Lower starting LR to prevent Epoch 1 overshooting
PHYS_BURN_IN = 10           # Skip first 10 cold-start GRU steps in ODE residual

POOL_FOLDERS = {
    0: "C:/Users/abh02/Desktop/Research/Dataset/Cyclic/Pool_0",
    1: "C:/Users/abh02/Desktop/Research/Dataset/Cyclic/Pool_1",
    2: "C:/Users/abh02/Desktop/Research/Dataset/Cyclic/Pool_2",
    3: "C:/Users/abh02/Desktop/Research/Dataset/Cyclic/Pool_3",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_pool_folders(pool_folders: dict = None) -> dict:
    pool_folders = dict(pool_folders) if pool_folders is not None else dict(POOL_FOLDERS)

    if all(os.path.isdir(p) for p in pool_folders.values()):
        return pool_folders

    search_roots = [r for r in ["/kaggle/input", "/kaggle/working", "."] if os.path.exists(r)]
    discovered = {}

    for root_base in search_roots:
        for dirpath, dirnames, _ in os.walk(root_base):
            for d in dirnames:
                m = re.match(r"^pool[_\-\s]?([0-3])$", d, re.IGNORECASE)
                if m:
                    pid = int(m.group(1))
                    candidate = os.path.join(dirpath, d)
                    if pid not in discovered or len(glob.glob(os.path.join(candidate, "*.csv"))) > 0:
                        discovered[pid] = candidate

    for pid in range(4):
        if not os.path.isdir(pool_folders.get(pid, "")) and pid in discovered:
            pool_folders[pid] = discovered[pid]

    return pool_folders


def load_cell_log_age(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)
    required = ["timestamp_s", "v_raw_V", "i_raw_A", "t_cell_degC", "EFC"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"LOG_AGE missing expected columns: {missing} in {path}")
    return df


def add_constant_ambient(df: pd.DataFrame, pool_id: int) -> pd.DataFrame:
    if pool_id not in POOL_ID_TO_AMBIENT_DEGC:
        raise ValueError(f"Unknown pool_id {pool_id}, expected one of {list(POOL_ID_TO_AMBIENT_DEGC)}")
    df = df.copy()
    df["t_amb_degC"] = float(POOL_ID_TO_AMBIENT_DEGC[pool_id])
    return df


def clean(df: pd.DataFrame, max_ambient_dev_degC: float = 12.0) -> pd.DataFrame:
    essential = ["timestamp_s", "i_raw_A", "v_raw_V", "t_cell_degC", "t_amb_degC", "EFC"]
    before = len(df)
    df = df.dropna(subset=essential).reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} rows with NaN in essential columns ({before} -> {after}).")

    is_cu_row = pd.Series(False, index=df.index)
    if "R0_mOhm" in df.columns:
        is_cu_row = is_cu_row | df["R0_mOhm"].notna()
    if "cap_aged_est_Ah" in df.columns:
        is_cu_row = is_cu_row | df["cap_aged_est_Ah"].notna()

    is_temp_anomaly = (df["t_cell_degC"] - df["t_amb_degC"]).abs() > max_ambient_dev_degC
    bad_mask = is_cu_row | is_temp_anomaly

    # Dilate mask by 150 steps (75 mins) on each side to strip full oil-bath heating/cooling ramps
    if bad_mask.any():
        bad_arr = np.convolve(bad_mask.values.astype(np.float32), np.ones(301, dtype=np.float32), mode="same") > 0
        n_bad = int(bad_arr.sum())
        df = df.loc[~bad_arr].reset_index(drop=True)
        print(f"Filtered {n_bad} Check-Up / bath-transition rows ({after} -> {len(df)}).")

    if len(df) > 1:
        dt = df["timestamp_s"].diff().dropna()
        print(f"dt stats -> median: {dt.median()}s, min: {dt.min()}s, max: {dt.max()}s")
    return df


def make_windows(df: pd.DataFrame, window_len: int, stride: int,
                  rest_current_threshold: float = 0.05, rest_lookback_s: float = 60.0,
                  ic_burn_in: int = 5):
    if len(df) < window_len:
        return []

    I = df["i_raw_A"].values.astype(np.float32)
    V = df["v_raw_V"].values.astype(np.float32)
    T_amb = df["t_amb_degC"].values.astype(np.float32)
    T_s = df["t_cell_degC"].values.astype(np.float32)
    EFC = df["EFC"].values.astype(np.float32)
    t = df["timestamp_s"].values.astype(np.float64)

    windows = []
    n = len(df)
    for start in range(0, n - window_len + 1, stride):
        end = start + window_len
        window_t = t[start:end]
        diffs = np.diff(window_t)
        dt = float(np.median(diffs))

        # Skip any window that spans across a deleted Check-Up time gap or non-positive dt
        if dt <= 0 or np.max(diffs) > 3.0 * dt:
            continue

        lookback_start = start
        while lookback_start > 0 and (t[start] - t[lookback_start - 1]) <= rest_lookback_s:
            lookback_start -= 1
        burn_in_end = min(start + ic_burn_in + 1, end)
        rest_segment_I = I[lookback_start:burn_in_end]
        is_rest = bool(np.all(np.abs(rest_segment_I) < rest_current_threshold)) if len(rest_segment_I) > 1 else False

        windows.append({
            "I": I[start:end],
            "V": V[start:end],
            "T_amb": T_amb[start:end],
            "T_s": T_s[start:end],
            "EFC": EFC[start:end],
            "dt": dt,
            "is_rest_start": is_rest,
            "start_idx": start,
        })
    return windows


class Normalizer:
    def __init__(self):
        self.stats = {}

    def fit(self, windows):
        I_all = np.concatenate([w["I"] for w in windows])
        V_all = np.concatenate([w["V"] for w in windows])
        Tamb_all = np.concatenate([w["T_amb"] for w in windows])
        Ts_all = np.concatenate([w["T_s"] for w in windows])
        dTs_all = Ts_all - Tamb_all

        self.stats["I"] = (float(I_all.mean()), float(I_all.std() + 1e-8))
        self.stats["V"] = (float(V_all.mean()), float(V_all.std() + 1e-8))
        self.stats["T_amb"] = (float(Tamb_all.mean()), float(Tamb_all.std() + 1e-8))
        self.stats["T"] = (float(Ts_all.mean()), float(Ts_all.std() + 1e-8))
        self.stats["dT_s"] = (float(dTs_all.mean()), float(dTs_all.std() + 1e-8))

        # Fit leakage-free Baseline 2 (const) and Baseline 3 (OLS on [1, I^2, |I|])
        # strictly on training split using memory-efficient 3x3 normal equations
        XtX = np.zeros((3, 3), dtype=np.float64)
        Xty = np.zeros(3, dtype=np.float64)
        for w in windows:
            iw = w["I"].astype(np.float64)
            yw = (w["T_s"] - w["T_amb"]).astype(np.float64)
            i2 = iw * iw
            ia = np.abs(iw)
            n_w = float(len(iw))

            s_i2 = float(i2.sum())
            s_ia = float(ia.sum())
            s_i4 = float((i2 * i2).sum())
            s_i3 = float((i2 * ia).sum())

            XtX[0, 0] += n_w
            XtX[0, 1] += s_i2
            XtX[0, 2] += s_ia
            XtX[1, 1] += s_i4
            XtX[1, 2] += s_i3
            XtX[2, 2] += s_i2

            Xty[0] += float(yw.sum())
            Xty[1] += float((i2 * yw).sum())
            Xty[2] += float((ia * yw).sum())

        XtX[1, 0] = XtX[0, 1]
        XtX[2, 0] = XtX[0, 2]
        XtX[2, 1] = XtX[1, 2]
        w_ols = np.linalg.lstsq(XtX, Xty, rcond=None)[0]

        self.stats["baseline_const_dT_s"] = float(dTs_all.mean())
        self.stats["baseline_poly_w"] = [float(x) for x in w_ols]
        return self

    def normalize_inputs(self, I, V, T_amb):
        I_n = (I - float(self.stats["I"][0])) / float(self.stats["I"][1])
        V_n = (V - float(self.stats["V"][0])) / float(self.stats["V"][1])
        T_amb_n = (T_amb - float(self.stats["T_amb"][0])) / float(self.stats["T_amb"][1])
        return torch.stack([I_n, V_n, T_amb_n], dim=-1)

    def denormalize_outputs(self, raw_dT_cs, dT_s_norm, T_amb):
        if "dT_s" in self.stats:
            mean_dTs, std_dTs = float(self.stats["dT_s"][0]), float(self.stats["dT_s"][1])
            T_surface = T_amb + (dT_s_norm * std_dTs + mean_dTs)
        else:
            mean_T, std_T = float(self.stats["T"][0]), float(self.stats["T"][1])
            T_surface = dT_s_norm * std_T + mean_T

        dT_cs = F.softplus(raw_dT_cs, beta=5.0)
        T_core = T_surface.detach() + dT_cs
        return T_core, T_surface


class BatteryThermalDataset(Dataset):
    def __init__(self, windows):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        return {
            "I": torch.tensor(w["I"], dtype=torch.float32),
            "V": torch.tensor(w["V"], dtype=torch.float32),
            "T_amb": torch.tensor(w["T_amb"], dtype=torch.float32),
            "T_s_true": torch.tensor(w["T_s"], dtype=torch.float32),
            "EFC": torch.tensor(w["EFC"], dtype=torch.float32),
            "dt": torch.tensor(w["dt"], dtype=torch.float32),
            "is_rest_start": torch.tensor(w["is_rest_start"], dtype=torch.bool),
        }


CELL_FILES = []


def build_cell_files_from_folders(pool_folders: dict = None, pattern: str = "*.csv"):
    resolved_folders = resolve_pool_folders(pool_folders)
    cell_files = []
    for pool_id, folder in resolved_folders.items():
        matches = sorted(glob.glob(os.path.join(folder, pattern)))
        if not matches and os.path.isdir(folder):
            matches = sorted(glob.glob(os.path.join(folder, "**", pattern), recursive=True))
        if not matches:
            print(f"WARNING: no files matched '{pattern}' in pool {pool_id} folder: {folder}")
        cell_files.extend([(path, pool_id) for path in matches])
        print(f"Pool {pool_id} ({folder}): found {len(matches)} file(s)")

    print(f"Total files discovered across all pools: {len(cell_files)}")
    return cell_files


def load_and_window_one_file(path: str, pool_id: int):
    print(f"  Loading {path} (pool_id={pool_id})...")
    df = load_cell_log_age(path)
    df = add_constant_ambient(df, pool_id)
    df = clean(df)
    print(f"    {len(df)} usable rows")
    return df


def build_multi_file_pipeline(cell_files=None,
                              val_per_pool: int = VAL_CELLS_PER_POOL,
                              holdout_per_pool: int = HOLDOUT_CELLS_PER_POOL,
                              batch_size: int = BATCH_SIZE):
    cell_files = cell_files if cell_files is not None else CELL_FILES
    if not cell_files:
        raise ValueError(
            "CELL_FILES is empty -- no CSV files were found in POOL_FOLDERS. "
            "If on Kaggle, verify that your Dataset is attached under /kaggle/input."
        )

    by_pool = {}
    for path, pool_id in cell_files:
        by_pool.setdefault(pool_id, []).append((path, pool_id))

    train_files = []
    val_files = []
    holdout_test_files = []

    # Stratified evenly-spaced whole-cell split per pool (train / val / test)
    # Eliminates both duplicate-protocol holdout bias and fresh-train/aged-val shift.
    for pid, flist in sorted(by_pool.items()):
        n_f = len(flist)
        if n_f > (val_per_pool + holdout_per_pool) and (val_per_pool > 0 or holdout_per_pool > 0):
            # Pick evenly spaced indices across sorted protocols for test, then val
            test_idxs = set(
                int(round((k + 0.5) * n_f / holdout_per_pool)) - 1
                for k in range(holdout_per_pool)
            ) if holdout_per_pool > 0 else set()
            test_idxs = {min(max(i, 0), n_f - 1) for i in test_idxs}

            rem_idxs = [i for i in range(n_f) if i not in test_idxs]
            val_pos = set(
                int(round((k + 0.5) * len(rem_idxs) / val_per_pool)) - 1
                for k in range(val_per_pool)
            ) if val_per_pool > 0 else set()
            val_idxs = {rem_idxs[min(max(p, 0), len(rem_idxs) - 1)] for p in val_pos}

            for i, item in enumerate(flist):
                if i in test_idxs:
                    holdout_test_files.append(item)
                elif i in val_idxs:
                    val_files.append(item)
                else:
                    train_files.append(item)
        else:
            # Small mock-dataset fallback
            if n_f >= 3:
                holdout_test_files.append(flist[-1])
                val_files.append(flist[-2])
                train_files.extend(flist[:-2])
            else:
                train_files.extend(flist)

    print(f"\nStratified Cell-Level Split: {len(train_files)} train cells (100% lifetime) | "
          f"{len(val_files)} unseen val cells | {len(holdout_test_files)} unseen test cells:")
    for vp, vpid in val_files:
        print(f"  [UNSEEN VAL  CELL] Pool {vpid}: {os.path.basename(vp)}")
    for hp, hpid in holdout_test_files:
        print(f"  [UNSEEN TEST CELL] Pool {hpid}: {os.path.basename(hp)}")

    all_train_windows = []
    all_val_windows = []
    train_pool_counts = {}
    max_efc_seen = 0.0

    for path, pool_id in train_files:
        df = load_and_window_one_file(path, pool_id)
        if len(df) < WINDOW_LEN:
            print(f"  WARNING: skipping {path} (only {len(df)} usable rows < WINDOW_LEN={WINDOW_LEN})")
            continue
        train_pool_counts[pool_id] = train_pool_counts.get(pool_id, 0) + 1
        max_efc_seen = max(max_efc_seen, float(df["EFC"].max()))
        all_train_windows.extend(make_windows(df, WINDOW_LEN, STRIDE))

    for path, pool_id in val_files:
        df = load_and_window_one_file(path, pool_id)
        if len(df) < WINDOW_LEN:
            print(f"  WARNING: skipping val {path} (only {len(df)} usable rows < WINDOW_LEN={WINDOW_LEN})")
            continue
        all_val_windows.extend(make_windows(df, WINDOW_LEN, STRIDE))

    print(f"\nTrain cells per pool: {train_pool_counts}")
    print(f"Total train windows: {len(all_train_windows)}, "
          f"Total val windows: {len(all_val_windows)}")
    print(f"Max EFC observed across train cells: {max_efc_seen:.2f}")

    print("Fitting normalizer & leakage-free train baselines on train cells...")
    normalizer = Normalizer().fit(all_train_windows)
    print("Normalizer stats:", normalizer.stats)

    train_ds = BatteryThermalDataset(all_train_windows)
    val_ds = BatteryThermalDataset(all_val_windows)

    pin_mem = torch.cuda.is_available()
    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_mem, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)

    return train_loader, val_loader, normalizer, max_efc_seen, holdout_test_files


# ============================================================================
# PART 2: PINN MODEL, PHYSICS PARAMETERS & CRANK-NICOLSON RESIDUAL
# ============================================================================
class ThermalPhysicsParams(nn.Module):
    def __init__(
        self,
        C_c_init: float,
        C_s_init: float,
        R_c_init: float,
        R_int_init: float,
        R_u_init: float,
        C_c_bounds: tuple = (0.8, 1.2),
        C_s_bounds: tuple = (0.8, 1.2),
        R_c_bounds: tuple = (0.6, 1.8),
        R_int_bounds: tuple = (0.7, 1.5),
        learnable_intrinsic: bool = True,
        EFC_ref: float = 4908.0,
        k_age_max: float = 3.0,
        alpha_T: float = 0.0165,  # Arrhenius temp coeff from PULSE data (25.6 mOhm @ 25C -> 37.1 mOhm @ 2.4C)
    ):
        super().__init__()
        self.learnable_intrinsic = learnable_intrinsic
        self.alpha_T = alpha_T

        self.register_buffer("C_c_init", torch.tensor(float(C_c_init)))
        self.register_buffer("C_s_init", torch.tensor(float(C_s_init)))
        self.register_buffer("R_c_init", torch.tensor(float(R_c_init)))
        self.register_buffer("R_int_init", torch.tensor(float(R_int_init)))
        self.register_buffer("EFC_ref", torch.tensor(float(EFC_ref)))
        self.k_age_max = k_age_max

        self.C_c_bounds = C_c_bounds
        self.C_s_bounds = C_s_bounds
        self.R_c_bounds = R_c_bounds
        self.R_int_bounds = R_int_bounds

        if learnable_intrinsic:
            self._raw_C_c = nn.Parameter(torch.tensor(0.0))
            self._raw_C_s = nn.Parameter(torch.tensor(0.0))
            self._raw_R_c = nn.Parameter(torch.tensor(0.0))
            self._raw_R_int = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("_raw_C_c", torch.tensor(0.0))
            self.register_buffer("_raw_C_s", torch.tensor(0.0))
            self.register_buffer("_raw_R_c", torch.tensor(0.0))
            self.register_buffer("_raw_R_int", torch.tensor(0.0))

        self._raw_k_age = nn.Parameter(torch.tensor(-2.0))

        self.register_buffer("R_u_bounds_abs", torch.tensor([0.2, 5.0]))
        R_u_init_clamped = min(max(R_u_init, 0.2), 5.0)
        self.register_buffer("R_u_init", torch.tensor(float(R_u_init_clamped)))
        frac_init = (R_u_init_clamped - 0.2) / (5.0 - 0.2)
        frac_init = min(max(frac_init, 1e-4), 1 - 1e-4)
        raw_init = torch.log(torch.tensor(frac_init / (1 - frac_init)))
        self._raw_R_u = nn.Parameter(raw_init)

    @staticmethod
    def _bounded(raw, init, bounds):
        lo, hi = bounds
        frac = torch.sigmoid(raw)
        mult = lo + frac * (hi - lo)
        return init * mult

    @property
    def C_c(self):
        return self._bounded(self._raw_C_c, self.C_c_init, self.C_c_bounds)

    @property
    def C_s(self):
        return self._bounded(self._raw_C_s, self.C_s_init, self.C_s_bounds)

    @property
    def R_c(self):
        return self._bounded(self._raw_R_c, self.R_c_init, self.R_c_bounds)

    @property
    def R_int(self):
        return self._bounded(self._raw_R_int, self.R_int_init, self.R_int_bounds)

    @property
    def k_age(self):
        return torch.sigmoid(self._raw_k_age) * self.k_age_max

    def R_int_effective(self, EFC, T_s=None):
        efc_norm = EFC / self.EFC_ref
        R_aged = self.R_int * (1.0 + self.k_age * efc_norm)
        if T_s is not None:
            temp_factor = torch.exp(torch.clamp(self.alpha_T * (25.0 - T_s), min=-0.5, max=1.2))
            return R_aged * temp_factor
        return R_aged

    @property
    def R_u(self):
        lo, hi = self.R_u_bounds_abs[0], self.R_u_bounds_abs[1]
        frac = torch.sigmoid(self._raw_R_u)
        return lo + frac * (hi - lo)

    def prior_loss(self):
        def _dev(x, init):
            return ((x - init) / init).pow(2)
        R_u_range = self.R_u_bounds_abs[1] - self.R_u_bounds_abs[0]
        return (
            _dev(self.C_c, self.C_c_init)
            + _dev(self.C_s, self.C_s_init)
            + _dev(self.R_c, self.R_c_init)
            + _dev(self.R_int, self.R_int_init)
            + ((self.R_u - self.R_u_init) / R_u_range).pow(2)
            + (self.k_age / self.k_age_max).pow(2)
        )

    def report(self):
        return {
            "C_c": self.C_c.item(),
            "C_s": self.C_s.item(),
            "R_c": self.R_c.item(),
            "R_int_fresh": self.R_int.item(),
            "k_age": self.k_age.item(),
            "R_u": self.R_u.item(),
        }


class ThermalPINN(nn.Module):
    def __init__(self, input_size: int = 3, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 2),
        )
        with torch.no_grad():
            self.head[-1].bias[0] = -1.0
            self.head[-1].bias[1] = 0.0

    def forward(self, x):
        h, _ = self.encoder(x)
        out = self.head(h)
        raw_dT_cs, dT_s_norm = out[..., 0], out[..., 1]
        return raw_dT_cs, dT_s_norm


def thermal_ode_residual(T_c, T_s, T_s_true, I, T_amb, EFC, dt, params: ThermalPhysicsParams,
                         burn_in: int = PHYS_BURN_IN):
    # Stabilized Crank-Nicolson (Trapezoidal Midpoint) Residual:
    # 1. Uses fixed T_s_true (instead of noisy, unconverged T_s_pred.detach()) for the
    #    dT_s/dt surface ramp inside r_c and r_s -> eliminates the positive feedback loop
    #    where shared-GRU jitter blew up L_phys mid-epoch (0.018 -> 0.199 / 28.9 spike).
    # 2. Skips the first `burn_in` timesteps of each window so zero-initialized GRU
    #    cold-start transients never inject artificial derivative spikes.
    dt_ = dt.unsqueeze(-1) if dt.dim() == 1 else dt

    dT_cs_b = (T_c - T_s.detach())[:, burn_in:]
    T_s_true_b = T_s_true[:, burn_in:]
    I_b = I[:, burn_in:]
    T_amb_b = T_amb[:, burn_in:]
    EFC_b = EFC[:, burn_in:]

    T_c_ode = T_s_true_b + dT_cs_b
    dT_c_dt = (T_c_ode[:, 1:] - T_c_ode[:, :-1]) / dt_
    dT_cs_mid = 0.5 * (dT_cs_b[:, 1:] + dT_cs_b[:, :-1])

    R_c_det = params.R_c.detach()
    C_c_det = params.C_c.detach()
    R_int_eff_all = params.R_int_effective(EFC_b, T_s=T_s_true_b).detach()
    dT_cs_steady_all = I_b.pow(2) * R_int_eff_all * R_c_det
    dT_cs_steady_mid = 0.5 * (dT_cs_steady_all[:, 1:] + dT_cs_steady_all[:, :-1])

    r_c = (R_c_det * C_c_det) * dT_c_dt + dT_cs_mid - dT_cs_steady_mid

    dT_s_dt_true = (T_s_true_b[:, 1:] - T_s_true_b[:, :-1]) / dt_
    T_s_mid_true = 0.5 * (T_s_true_b[:, 1:] + T_s_true_b[:, :-1])
    T_amb_mid = 0.5 * (T_amb_b[:, 1:] + T_amb_b[:, :-1])
    r_s = params.C_s * dT_s_dt_true - dT_cs_mid.detach() / params.R_c + (T_s_mid_true - T_amb_mid) / params.R_u

    return r_c, r_s


def pinn_loss(
    T_c_pred, T_s_pred,
    T_s_true,
    I, T_amb, EFC, dt,
    params: ThermalPhysicsParams,
    lambda_data: float = 1.0,
    lambda_phys: float = 2.0,
    lambda_ic: float = 0.1,
    lambda_prior: float = 0.1,
    is_rest_start=None,
    ic_burn_in: int = 5,
):
    L_data = F.mse_loss(T_s_pred, T_s_true)

    r_c, r_s = thermal_ode_residual(T_c_pred, T_s_pred, T_s_true, I, T_amb, EFC, dt, params)
    # 2 * SmoothL1(beta=1.0) equals exact MSE (r^2) for |r| < 1.0 degC while linearly
    # capping extreme 1-step sensor glitches so a single outlier can never explode the GRU.
    loss_rc = 2.0 * F.smooth_l1_loss(r_c, torch.zeros_like(r_c), beta=1.0)
    loss_rs = 2.0 * F.smooth_l1_loss(r_s, torch.zeros_like(r_s), beta=1.0)
    L_phys = loss_rc + 0.05 * loss_rs

    ic_per_sample = (
        (T_c_pred[:, ic_burn_in] - T_s_pred[:, ic_burn_in].detach()).pow(2)
        + (T_s_pred[:, ic_burn_in] - T_s_true[:, ic_burn_in]).pow(2)
    )
    if is_rest_start is not None:
        mask = is_rest_start.float()
        denom = mask.sum().clamp(min=1.0)
        L_ic = (ic_per_sample * mask).sum() / denom
    else:
        L_ic = ic_per_sample.mean()

    L_prior = params.prior_loss()
    L_total = lambda_data * L_data + lambda_phys * L_phys + lambda_ic * L_ic + lambda_prior * L_prior

    return {
        "total": L_total,
        "data": L_data.detach(),
        "phys": L_phys.detach(),
        "ic": L_ic.detach(),
        "prior": L_prior.detach(),
    }


def train_step(model, params, batch, optimizer, normalizer, lambda_weights, device, ic_burn_in=5):
    model.train()
    optimizer.zero_grad()

    I = batch["I"].to(device)
    V = batch["V"].to(device)
    T_amb = batch["T_amb"].to(device)
    T_s_true = batch["T_s_true"].to(device)
    EFC = batch["EFC"].to(device)
    dt = batch["dt"].to(device)
    is_rest_start = batch["is_rest_start"].to(device) if "is_rest_start" in batch else None

    x = normalizer.normalize_inputs(I, V, T_amb)
    raw_dT_cs, dT_s_norm = model(x)
    T_c_pred, T_s_pred = normalizer.denormalize_outputs(raw_dT_cs, dT_s_norm, T_amb)

    losses = pinn_loss(
        T_c_pred, T_s_pred,
        T_s_true,
        I, T_amb, EFC, dt,
        params,
        is_rest_start=is_rest_start,
        ic_burn_in=ic_burn_in,
        **lambda_weights,
    )

    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.parameters()) + list(params.parameters()), max_norm=1.0
    )
    optimizer.step()
    return {k: (v.item() if torch.is_tensor(v) else v) for k, v in losses.items()}


@torch.no_grad()
def val_step(model, params, batch, normalizer, lambda_weights, device, ic_burn_in=5):
    model.eval()

    I = batch["I"].to(device)
    V = batch["V"].to(device)
    T_amb = batch["T_amb"].to(device)
    T_s_true = batch["T_s_true"].to(device)
    EFC = batch["EFC"].to(device)
    dt = batch["dt"].to(device)
    is_rest_start = batch["is_rest_start"].to(device) if "is_rest_start" in batch else None

    x = normalizer.normalize_inputs(I, V, T_amb)
    raw_dT_cs, dT_s_norm = model(x)
    T_c_pred, T_s_pred = normalizer.denormalize_outputs(raw_dT_cs, dT_s_norm, T_amb)

    losses = pinn_loss(
        T_c_pred, T_s_pred,
        T_s_true,
        I, T_amb, EFC, dt,
        params,
        is_rest_start=is_rest_start,
        ic_burn_in=ic_burn_in,
        **lambda_weights,
    )
    return {k: (v.item() if torch.is_tensor(v) else v) for k, v in losses.items()}


def plot_step_history(step_history, save_path="checkpoints/loss_curves_live.png"):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    if len(step_history["step"]) < 2:
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    components = ["total", "data", "phys", "ic", "prior"]

    for ax, comp in zip(axes, components):
        vals = step_history[comp]
        ax.plot(step_history["step"], vals, color="#2ca02c")
        ax.set_title(f"L_{comp} (recent avg, train)")
        ax.set_xlabel("training step (batch count)")
        ax.set_ylabel("loss")
        if any(v > 0 for v in vals):
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    for ax in axes[len(components):]:
        ax.axis("off")

    fig.suptitle("Live training progress (updates every log_every batches)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_history(history, save_path="checkpoints/loss_curves.png"):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    epochs = range(1, len(history["train"]) + 1)
    components = ["total", "data", "phys", "ic", "prior"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, comp in zip(axes, components):
        train_vals = [h[comp] for h in history["train"]]
        val_vals = [h[comp] for h in history["val"]]
        ax.plot(epochs, train_vals, label="train", color="#1f77b4")
        ax.plot(epochs, val_vals, label="val", color="#d62728")
        ax.set_title(f"L_{comp}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        if any(v > 0 for v in train_vals + val_vals):
            ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
    for ax in axes[len(components):]:
        ax.axis("off")

    fig.suptitle("Battery PINN training progress")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def train(
    model, params, train_loader, val_loader, normalizer,
    lambda_weights=None, num_epochs=50, lr=1e-3,
    checkpoint_path="checkpoints/thermal_pinn.pt",
    device=None,
    early_stopping_patience=10,
    holdout_test_files=None,
    seed: int = 42,
    run_pure_gru: bool = False,
):
    if lambda_weights is None:
        lambda_weights = {"lambda_data": 1.0, "lambda_phys": 2.0, "lambda_ic": 0.1, "lambda_prior": 0.1}

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    params.to(device)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(params.parameters()), lr=lr
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    best_val_loss = float("inf")
    epochs_since_improvement = 0
    history = {"train": [], "val": []}

    n_train_batches_total = len(train_loader)
    n_val_batches_total = len(val_loader)
    mode_tag = "PURE_GRU_ABLATION" if run_pure_gru else "THERMAL_PINN_CN"
    print(f"Starting training [{mode_tag}, seed={seed}]: {n_train_batches_total} train batches, "
          f"{n_val_batches_total} val batches per epoch, device={device}")

    log_every = 200
    global_step = 0
    step_history = {"step": [], "total": [], "data": [], "phys": [], "ic": [], "prior": []}
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    live_plot_path = os.path.join(os.path.dirname(checkpoint_path) or ".", f"{stem}_live.png")
    epoch_plot_path = os.path.join(os.path.dirname(checkpoint_path) or ".", f"{stem}_curves.png")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_totals = {"total": 0.0, "data": 0.0, "phys": 0.0, "ic": 0.0, "prior": 0.0}
        window_totals = {"total": 0.0, "data": 0.0, "phys": 0.0, "ic": 0.0, "prior": 0.0}
        window_count = 0
        n_train_batches = 0
        for i, batch in enumerate(train_loader, 1):
            losses = train_step(model, params, batch, optimizer, normalizer, lambda_weights, device)
            for k in train_totals:
                train_totals[k] += losses[k]
                window_totals[k] += losses[k]
            n_train_batches += 1
            window_count += 1
            global_step += 1

            if i % log_every == 0 or i == n_train_batches_total:
                window_avg = {k: v / window_count for k, v in window_totals.items()}
                elapsed_so_far = time.time() - t0
                print(f"  [train] epoch {epoch} | batch {i:6d}/{n_train_batches_total} "
                      f"({elapsed_so_far:.1f}s) | recent avg total_loss={window_avg['total']:.5f}")

                step_history["step"].append(global_step)
                for k in ["total", "data", "phys", "ic", "prior"]:
                    step_history[k].append(window_avg[k])
                plot_step_history(step_history, save_path=live_plot_path)

                window_totals = {k: 0.0 for k in window_totals}
                window_count = 0
        train_avg = {k: v / max(n_train_batches, 1) for k, v in train_totals.items()}

        val_totals = {"total": 0.0, "data": 0.0, "phys": 0.0, "ic": 0.0, "prior": 0.0}
        n_val_batches = 0
        for i, batch in enumerate(val_loader, 1):
            losses = val_step(model, params, batch, normalizer, lambda_weights, device)
            for k in val_totals:
                val_totals[k] += losses[k]
            n_val_batches += 1

            if i % 200 == 0 or i == n_val_batches_total:
                print(f"  [val]   epoch {epoch} | batch {i:6d}/{n_val_batches_total}")
        val_avg = {k: v / max(n_val_batches, 1) for k, v in val_totals.items()}

        scheduler.step(val_avg["total"])

        history["train"].append(train_avg)
        history["val"].append(val_avg)

        elapsed = time.time() - t0
        print(f"\n{'='*70}")
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{num_epochs}  ({elapsed:.1f}s)  [{mode_tag} | seed={seed} | lr={cur_lr:.2e}]")
        print(f"  train | total={train_avg['total']:.5f}  data={train_avg['data']:.5f}  "
              f"phys={train_avg['phys']:.5f}  ic={train_avg['ic']:.5f}  prior={train_avg['prior']:.5f}")
        print(f"  val   | total={val_avg['total']:.5f}  data={val_avg['data']:.5f}  "
              f"phys={val_avg['phys']:.5f}  ic={val_avg['ic']:.5f}  prior={val_avg['prior']:.5f}")
        p = params.report()
        print(f"  physics | C_c={p['C_c']:.3f}  C_s={p['C_s']:.3f}  R_c={p['R_c']:.3f}  "
              f"R_int_fresh={p['R_int_fresh']:.5f}  k_age={p['k_age']:.3f}  R_u={p['R_u']:.3f}")

        plot_history(history, save_path=epoch_plot_path)

        if val_avg["total"] < best_val_loss:
            best_val_loss = val_avg["total"]
            epochs_since_improvement = 0
            torch.save({
                "epoch": epoch,
                "seed": seed,
                "run_pure_gru": run_pure_gru,
                "discretization": "crank_nicolson",
                "model_state_dict": model.state_dict(),
                "params_state_dict": params.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "normalizer_stats": normalizer.stats,
                "val_loss": best_val_loss,
                "lambda_weights": lambda_weights,
                "holdout_test_files": [os.path.basename(p) for p, _ in (holdout_test_files or [])],
            }, checkpoint_path)
            print(f"  >> new best checkpoint saved -> {checkpoint_path} (val_total={best_val_loss:.5f})")
        else:
            epochs_since_improvement += 1
            print(f"  no improvement for {epochs_since_improvement} epoch(s) "
                  f"(best={best_val_loss:.5f} at earlier epoch)")

        if early_stopping_patience is not None and epochs_since_improvement >= early_stopping_patience:
            print(f"\nEarly stopping: val_total has not improved for "
                  f"{early_stopping_patience} consecutive epochs. Stopping at epoch {epoch} "
                  f"(best val_total={best_val_loss:.5f}).")
            break

    return history


if __name__ == "__main__":
    set_seed(SEED)
    sys.modules["battery_pinn_data_pipeline"] = sys.modules[__name__]
    cell_files = build_cell_files_from_folders()
    train_loader, val_loader, normalizer, max_efc_seen, holdout_test_files = build_multi_file_pipeline(cell_files)

    model = ThermalPINN(input_size=3, hidden_size=64, num_layers=2)
    params = ThermalPhysicsParams(
        C_c_init=33.2, C_s_init=3.2, R_c_init=3.06, R_int_init=0.0256, R_u_init=1.5,
        C_c_bounds=(0.8, 1.2), C_s_bounds=(0.8, 1.2), R_c_bounds=(0.6, 1.8),
        R_int_bounds=(0.7, 1.5),
        k_age_max=3.0,
        EFC_ref=max_efc_seen,
    )

    if RUN_PURE_GRU:
        lambda_weights = {"lambda_data": 1.0, "lambda_phys": 0.0, "lambda_ic": 0.0, "lambda_prior": 0.0}
        ckpt_path = f"checkpoints/pure_gru_seed{SEED}.pt"
    else:
        lambda_weights = {"lambda_data": 1.0, "lambda_phys": 2.0, "lambda_ic": 0.1, "lambda_prior": 0.1}
        ckpt_path = f"checkpoints/thermal_pinn_seed{SEED}.pt"

    print(f"Model parameter count: {sum(p.numel() for p in model.parameters())}")
    print(f"Run Mode: {'PURE GRU ABLATION' if RUN_PURE_GRU else 'THERMAL PINN (Stabilized Crank-Nicolson v4.1)'} | Seed: {SEED}")
    print(f"Batch Size: {BATCH_SIZE} | Initial LR: {LEARNING_RATE} | Checkpoint: {ckpt_path}")
    print("Initial physics params:", params.report())

    history = train(
        model, params, train_loader, val_loader, normalizer,
        lambda_weights=lambda_weights,
        num_epochs=50,
        lr=LEARNING_RATE,
        checkpoint_path=ckpt_path,
        holdout_test_files=holdout_test_files,
        seed=SEED,
        run_pure_gru=RUN_PURE_GRU,
    )
