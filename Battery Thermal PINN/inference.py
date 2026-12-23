"""
Lightweight BMS Inference for Unified Battery Thermal PINN (v4.1)

Requires ONLY runtime telemetry: current (I), voltage (V), and ambient temperature (T_amb).
No OCV-SOC lookup tables, SOC observers, or EFC aging counters are used at inference.

Usage:
    python inference.py
    python inference.py --input data/p043_validation_slice.csv --t-amb 25.0 --plot
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch

from train_pinn import ThermalPINN, Normalizer


def load_telemetry_csv(path: str, default_t_amb: float) -> pd.DataFrame:
    """Load comma- or semicolon-delimited battery telemetry CSV."""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

    required = ["i_raw_A", "v_raw_V"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    if "t_amb_degC" not in df.columns:
        df["t_amb_degC"] = float(default_t_amb)

    return df.dropna(subset=["i_raw_A", "v_raw_V", "t_amb_degC"]).reset_index(drop=True)


@torch.no_grad()
def predict_streaming(
    model: ThermalPINN,
    normalizer: Normalizer,
    I: np.ndarray,
    V: np.ndarray,
    T_amb: np.ndarray,
    device: torch.device,
    chunk_size: int = 16384,
):
    """Exact streaming GRU inference with constant memory for long trajectories."""
    n = len(I)
    T_core = np.empty(n, dtype=np.float32)
    T_surf = np.empty(n, dtype=np.float32)

    h = None
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        I_t = torch.from_numpy(I[s:e]).unsqueeze(0).to(device)
        V_t = torch.from_numpy(V[s:e]).unsqueeze(0).to(device)
        Ta_t = torch.from_numpy(T_amb[s:e]).unsqueeze(0).to(device)

        x = normalizer.normalize_inputs(I_t, V_t, Ta_t)
        h_out, h = model.encoder(x, h)
        out = model.head(h_out)
        raw_dT_cs, dT_s_norm = out[..., 0], out[..., 1]

        Tc_pred, Ts_pred = normalizer.denormalize_outputs(raw_dT_cs, dT_s_norm, Ta_t)
        T_core[s:e] = Tc_pred.squeeze(0).cpu().numpy()
        T_surf[s:e] = Ts_pred.squeeze(0).cpu().numpy()

    return T_core, T_surf


def save_plot(df: pd.DataFrame, save_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_axis = df["time_s"] / 60.0 if "time_s" in df.columns else np.arange(len(df))
    x_label = "Time (min)" if "time_s" in df.columns else "Timestep"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    if "t_cell_degC" in df.columns:
        ax1.plot(x_axis, df["t_cell_degC"], label="Measured Surface $T_s$", color="black", lw=1.5)
    ax1.plot(x_axis, df["Ts_pinn_degC"], label="PINN Surface $\\hat{T}_s$", color="#1f77b4", ls="--")
    ax1.plot(x_axis, df["Tc_pinn_degC"], label="PINN Inferred Core $\\hat{T}_c$", color="#d62728", lw=1.5)
    ax1.fill_between(
        x_axis, df["Tc_low30_degC"], df["Tc_high30_degC"],
        color="#d62728", alpha=0.15, label="Core $\\pm 30\\%$ $\\Delta T_{cs}$ Band"
    )
    ax1.set_ylabel("Temperature (°C)")
    ax1.set_title("Thermal PINN v4.1 — Real-Time Core & Surface Estimation")
    ax1.legend(loc="best")
    ax1.grid(alpha=0.3)

    ax2.plot(x_axis, df["dT_cs_pinn_degC"], color="#d62728", lw=1.5, label="$\\Delta\\hat{T}_{cs} = \\hat{T}_c - \\hat{T}_s$")
    ax2.set_ylabel("$\\Delta T_{cs}$ (°C)")
    ax2.set_xlabel(x_label)
    ax2.legend(loc="best")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved trajectory plot -> {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Unified Battery Thermal PINN inference.")
    parser.add_argument("--checkpoint", default="checkpoints/thermal_pinn_seed42.pt", help="Path to .pt checkpoint")
    parser.add_argument("--input", default="data/p043_validation_slice.csv", help="Input telemetry CSV")
    parser.add_argument("--output", default="results/pinn_predictions.csv", help="Output predictions CSV")
    parser.add_argument("--t-amb", type=float, default=25.0, help="Fallback ambient temp (°C) if not in CSV")
    parser.add_argument("--chunk-size", type=int, default=16384, help="GRU streaming chunk size")
    parser.add_argument("--plot", action="store_true", help="Save a trajectory comparison plot")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load checkpoint & deployable model (physics ODE params not needed at runtime)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ThermalPINN(input_size=3, hidden_size=64, num_layers=2, dropout=0.1).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    normalizer = Normalizer()
    normalizer.stats = ckpt["normalizer_stats"]

    print(f"Loaded {args.checkpoint} (epoch={ckpt.get('epoch')}, seed={ckpt.get('seed')}, device={device})")

    # 2. Load telemetry & run streaming inference
    df = load_telemetry_csv(args.input, default_t_amb=args.t_amb)
    I = df["i_raw_A"].values.astype(np.float32)
    V = df["v_raw_V"].values.astype(np.float32)
    T_amb = df["t_amb_degC"].values.astype(np.float32)

    Tc_pred, Ts_pred = predict_streaming(model, normalizer, I, V, T_amb, device, chunk_size=args.chunk_size)
    dT_cs = Tc_pred - Ts_pred

    # 3. Save predictions (with +/-30% parametric uncertainty band on dT_cs)
    out_df = df.copy()
    out_df["Ts_pinn_degC"] = Ts_pred
    out_df["Tc_pinn_degC"] = Tc_pred
    out_df["dT_cs_pinn_degC"] = dT_cs
    out_df["Tc_low30_degC"] = Ts_pred + 0.70 * dT_cs
    out_df["Tc_high30_degC"] = Ts_pred + 1.30 * dT_cs

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_df.to_csv(args.output, index=False, float_format="%.6f")
    print(f"Saved {len(out_df):,} predictions -> {args.output}")

    # 4. Print summary metrics
    print(f"\n--- Inference Summary ({len(out_df):,} steps) ---")
    print(f"  PINN Surface Ts : min={Ts_pred.min():.2f} °C | max={Ts_pred.max():.2f} °C")
    print(f"  PINN Core    Tc : min={Tc_pred.min():.2f} °C | max={Tc_pred.max():.2f} °C")
    print(f"  Core-Surf dT_cs : mean={dT_cs.mean():.3f} °C | max={dT_cs.max():.3f} °C")

    if "t_cell_degC" in out_df.columns:
        err = Ts_pred - out_df["t_cell_degC"].values
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        print(f"  Surface Error   : RMSE={rmse:.3f} °C | MAE={mae:.3f} °C")

    if args.plot:
        plot_path = os.path.splitext(args.output)[0] + ".png"
        save_plot(out_df, plot_path)


if __name__ == "__main__":
    main()