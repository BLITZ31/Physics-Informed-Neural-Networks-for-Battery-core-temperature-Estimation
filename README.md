# Unified Battery Thermal PINN

**Physics-Informed Neural Network for Non-Invasive Li-Ion Core Temperature Estimation**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

Commercial Battery Management Systems (BMS) only measure external casing temperature ($T_s$), which lags behind internal jelly-roll heating ($T_c$) during high-rate cycling. This repository implements a lightweight **40,354-parameter Physics-Informed Neural Network** that infers unobserved internal core temperature $T_c(t)$ alongside surface temperature $T_s(t)$ in real time using **only basic runtime BMS telemetry**: current $I(t)$, terminal voltage $V(t)$, and ambient temperature $T_{\text{amb}}(t)$.

Trained across **144 LG INR18650HG2 cells** ($0^\circ\text{C}$ to $40^\circ\text{C}$) with **zero core-temperature ground-truth labels**, the model embeds a two-node lumped thermal ODE directly into its offline training loss and is independently cross-validated against **3D Ansys Fluent CFD** ($\Delta T_{cs}$ RMSE = **$0.087^\circ\text{C}$**, $r = 0.855$).

![Unseen Holdout Trajectory](Assets/validation_trajectory_heldout.png)

---

## Key Engineering Highlights

* **Zero-Label Core Observability:** Infers internal core-to-surface temperature differentials ($\Delta T_{cs} = T_c - T_s$) without destructive internal thermocouples or core-temperature training labels.
* **Strict Runtime Minimalism:** All physics equations, thermal constants, EFC aging counters, and Arrhenius resistance curves are confined strictly to the offline training loss. At inference, the deployable 2-layer GRU takes only $(I, V, T_{\text{amb}})$—no OCV-SOC lookup tables or SOC observers required.
* **Stabilized Crank-Nicolson Residuals:** Replaces checkerboard-prone 3-point central differences with 2-point trapezoidal midpoint discretization anchored to measured $T_{s,\text{true}}$, paired with a 10-step burn-in exclusion and scaled Huber (`SmoothL1`) outlier robustness—cutting step-to-step gradient roughness by **9.4×**.
* **Inverse-Problem Identifiability Fixes:** Diagnosed and eliminated three sequential optimizer collapse modes ($C_c/R_{\text{int}}$ forcing collapse, $R_u \to \infty$ adiabatic loophole, and $k_{\text{age}}$ ceiling saturation) using bounded sigmoid reparameterization, scale-normalized Bayesian parameter priors ($\mathcal{L}_{\text{prior}}$), and gradient decoupling.
* **Non-Circular 3D CFD Validation:** Independently validated against transient 3D conjugate heat transfer simulations in Ansys Fluent under an elevated external cooling coefficient ($h = 74\text{ W/(m}^2\cdot\text{K)}$), verified via ASME 3-grid Richardson extrapolation ($\text{GCI}_{\text{fine}}^{21} = 0.835\%$).

---

## Architecture & Physics Formulation

### Deployable Network (40,354 Parameters)
A causal 2-layer GRU ($H = 64$, dropout $= 0.1$) feeds a 2-layer $\tanh$ MLP head with a structurally coupled, gradient-decoupled output reconstruction:

$$\hat{T}_s(t) = T_{\text{amb}}(t) + \Delta\hat{T}_s(t)$$

$$\Delta\hat{T}_{cs}(t) = \text{Softplus}(\text{raw}_{\Delta T_{cs}}(t);\ \beta = 5.0) \ge 0$$

$$\hat{T}_c(t) = \text{stopgrad}(\hat{T}_s(t)) + \Delta\hat{T}_{cs}(t)$$

This guarantees physical non-negativity ($\hat{T}_c \ge \hat{T}_s$) by construction while shielding the supervised surface branch from physics-residual gradient noise.

### Training-Only Governing Physics
During offline training, predictions are constrained by a two-node lumped thermal RC network with aging- and Arrhenius temperature-dependent Joule heating:

$$C_c \frac{dT_c}{dt} = I^2 R_{\text{int,eff}}(\text{EFC}, T_s) - \frac{T_c - T_s}{R_c}$$

$$C_s \frac{dT_s}{dt} = \frac{T_c - T_s}{R_c} - \frac{T_s - T_{\text{amb}}}{R_u}$$

where cell-intrinsic parameters ($C_c = 33.2\text{ J/K}$, $C_s = 3.2\text{ J/K}$, $R_c = 3.06\text{ K/W}$, $R_{\text{int}} = 25.6\text{ m}\Omega$, $\alpha_T = 0.0165\text{ K}^{-1}$) are partitioned from rig-specific convective cooling ($R_u \in [0.2, 5.0]\text{ K/W}$).

---

## Key Results

### 1. Unseen Sub-Zero Holdout Benchmark (`P019_3_S05_C02`, $T_{\text{amb}} = 0^\circ\text{C}$, 77,608 steps)

Evaluated via a strict leakage-free whole-cell split (**120 train / 16 unseen val / 8 unseen holdout test cells**):

| Method | Surface RMSE (°C) | Surface MAE (°C) | 95th Pct (°C) | Max Error (°C) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline 1: $T_s = T_{\text{amb}}$ | 3.798 | 3.264 | 6.770 | 10.541 |
| Baseline 2: $T_{\text{amb}} + \text{const}$ (Train-Set) | 3.081 | 2.396 | 5.899 | 9.670 |
| Baseline 3: OLS $f(I, I^2)$ (Train-Set) | 2.862 | 2.406 | 5.310 | 9.275 |
| Baseline 4: Pure 2-Node ODE Observer | 3.330 | 2.930 | 5.841 | 9.625 |
| **Unified Thermal PINN** | **0.963** | **0.811** | **1.747** | **4.637** |

* **66.4% RMSE reduction** over the best statistical baseline (OLS) and **71.1% reduction** over the Pure 2-Node ODE observer.
* **Ablation check:** Setting `RUN_PURE_GRU = True` ($\lambda_{\text{phys}} = 0$) leaves $\Delta T_{cs}$ frozen at $0.001^\circ\text{C}$, confirming physics supervision is indispensable for zero-label core estimation.

### 2. Independent 3D Ansys Fluent CFD Cross-Validation (Unseen Cell `P043`, $25^\circ\text{C}$, 1C Discharge)

Full comparison data is included in [Result/p043_pinn_vs_cfd.csv](Result/p043_pinn_vs_cfd.csv).

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Full-Cycle Surface RMSE | **0.390 °C** | vs. 1.579 °C for Pure 2-Node ODE |
| 1C Discharge Window Surface RMSE | **0.276 °C** | $t = 0\text{--}3600\text{ s}$ |
| Core-to-Surface $\Delta T_{cs}$ RMSE vs. CFD | **0.087 °C** | Elevated cooling stress test ($h = 74\text{ W/(m}^2\cdot\text{K)}$) |
| Core-to-Surface $\Delta T_{cs}$ MAE / Pearson $r$ | **0.059 °C / 0.855** | Confirms quasi-steady $h$-invariance of internal $\Delta T_{cs}$ |
| ASME CFD Mesh Verification ($\text{GCI}_{\text{fine}}^{21}$) | **0.835%** | 3-grid study (38.4k / 106.8k / 284.5k elements) |

### 3. Downstream Degradation Relevance
Under 2C–4C fast charging, quadratic $I^2 R_{\text{int}} R_c$ scaling drives internal $\Delta T_{cs}$ to $2.75\text{--}19.5^\circ\text{C}$. Relying solely on surface sensors underestimates Arrhenius SEI degradation rates ($E_a = 50\text{ kJ/mol}$) by **19.8%–102.5%** on fresh cells and **43.1%–220.0%** on 2× aged cells.

---

## Repository Structure

```text
Physics-Informed-Neural-Networks-for-Battery-core-temperature-Estimation/
├── README.md
├── requirements.txt
├── .gitattributes
├── Battery Thermal PINN/
│   ├── train_pinn.py                     # Full preprocessing, Crank-Nicolson PINN training & ablation pipeline
│   └── inference.py                      # Lightweight inference script using saved checkpoint
├── checkpoint/
│   └── thermal_pinn_seed42.zip           # Trained v4.1 PyTorch checkpoint (Epoch 24, 40,354 params)
├── Data/
│   ├── p043_validation_slice.csv         # 40 KB unseen Pool 2 validation slice for instant testing
│   └── Heldout test files.7z             # Compressed unseen holdout test cells
├── Result/
│   └── p043_pinn_vs_cfd.csv              # PINN vs. 3D Ansys Fluent CFD trajectory comparison
└── Assets/
    ├── validation_trajectory_heldout.png # Unseen Pool 0 holdout trajectory comparison
    └── thermal_pinn_seed42_curves.png    # 5-panel training & validation loss curves

```
---
## Dataset & Credits

All training and evaluation data in this project are sourced from the open-access **KIT LG INR18650HG2 Battery Aging Dataset (v2 — Log Data)** published by researchers at the Karlsruhe Institute of Technology (KIT). Because the full cyclic aging corpus is too large to host directly on GitHub, only a 40 KB validation slice (`Data/p043_validation_slice.csv`) and compressed unseen holdout cells (`Data/Heldout test files.7z`) are included here for immediate testing.

* **Official Dataset Archive (RADAR4KIT):** [https://doi.org/10.35097/kww7jv8ajuvchcah](https://doi.org/10.35097/kww7jv8ajuvchcah)
* **Official Kaggle Mirror (Log Data v2):** [kaggle.com/datasets/matthiasluh/battery-aging-dataset-measurement-data-v2](https://www.kaggle.com/datasets/matthiasluh/battery-aging-dataset-measurement-data-v2/)
* **Companion Paper (*Scientific Data*, 2024):** [https://doi.org/10.1038/s41597-024-03831-x](https://doi.org/10.1038/s41597-024-03831-x)

### Citation
If you use this dataset or build on this work, please cite the original authors:

> Luh, M., & Blank, T. (2024). *Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell*. Scientific Data, 11, 1004. https://doi.org/10.1038/s41597-024-03831-x

```bibtex
@article{luh2024comprehensive,
  title={Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell},
  author={Luh, Matthias and Blank, Thomas},
  journal={Scientific Data},
  volume={11},
  number={1},
  pages={1004},
  year={2024},
  publisher={Nature Publishing Group},
  doi={10.1038/s41597-024-03831-x}
}

