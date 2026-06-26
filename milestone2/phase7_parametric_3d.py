"""
Phase 7: Analytical Parametric Sweep
========================================
Milestone 2 · Parametric Studies

NOTE (H8): Despite the filename containing "3d", this module runs
ZERO FEniCSx/DOLFINx code. It performs pure NumPy analytical sweeps
using the 0D functions from Phase 2 (Beer-Lambert + Gärtner) and
Phase 3 (Butler-Volmer operating point). No mesh generation, no FEM
assembly, no 3D field solutions. The "3d" suffix reflects that it
belongs to the Milestone 2 (3D) module set, not that it performs
3D computation.

Performs voltage and irradiance sweeps using the Phase 2/3
analytical pipeline (no FEniCSx required).

Parameter sweeps (implemented):
    1. Applied voltage: 0.8–2.5 V (40 points)
    2. Solar irradiance: 1–100 suns

Note: Inter-electrode spacing and flow rate sweeps were planned
but are not yet implemented (require mesh regeneration per point).

Usage (any platform — no WSL2 needed):
    python3 milestone2/phase7_parametric_3d.py

Output:
    results/plots/phase7_parametric_*.{png,pdf}
    results/data/phase7_parametric_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from milestone2.phase2_light_3d import compute_photocurrent_map
from milestone2.phase3_electrochemistry_3d import compute_operating_point


# =============================================================================
# Voltage Sweep (Pure NumPy — fast)
# =============================================================================
def voltage_sweep(verbose: bool = True) -> dict:
    """
    Sweep V_applied and compute STH, η_F, J_op.

    Does not require FEniCSx — uses analytical flow + Phase 2/3.

    Args:
        verbose: Print progress.

    Returns:
        dict with arrays of V, STH, eta_F, J_op.
    """
    if verbose:
        print("=" * 60)
        print("Phase 7: Voltage Sweep")
        print("=" * 60)

    voltages = np.linspace(0.8, 2.5, 40)
    light = compute_photocurrent_map(verbose=False)

    STH_vals = []
    eta_F_vals = []
    J_op_vals = []

    for V in voltages:
        op = compute_operating_point(light, V_applied=V, verbose=False)
        STH_vals.append(op["STH"])
        eta_F_vals.append(op["eta_F"] * 100)
        J_op_vals.append(op["J_op"] / 10.0)  # mA/cm²
        # WP4: Sanity assertion
        assert op["STH"] <= 100.0 + 1e-6, f"STH={op['STH']:.4f}% > 100% at V={V:.2f}V"

    results = {
        "voltages": voltages,
        "STH": np.array(STH_vals),
        "eta_F": np.array(eta_F_vals),
        "J_op": np.array(J_op_vals),
    }

    if verbose:
        idx_best = np.argmax(results["STH"])
        print(
            f"  Peak STH:  {results['STH'][idx_best]:.4f}% "
            f"at V = {voltages[idx_best]:.2f}V"
        )
        print(f"  Peak η_F:  {np.max(results['eta_F']):.2f}%")

    return results


# =============================================================================
# Solar Concentration Sweep
# =============================================================================
def irradiance_sweep(verbose: bool = True) -> dict:
    """
    Sweep solar irradiance (1-100 suns) and compute performance.

    Args:
        verbose: Print progress.

    Returns:
        dict with arrays of P_solar, STH, J_ph.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Phase 7: Irradiance Sweep")
        print("=" * 60)

    suns = np.array([1, 2, 5, 10, 20, 50, 100])
    P_values = suns * 1000  # W/m²

    STH_vals = []
    J_ph_vals = []

    for P in P_values:
        light = compute_photocurrent_map(P_solar=P, verbose=False)
        op = compute_operating_point(light, verbose=False)
        STH_vals.append(op["STH"])
        J_ph_vals.append(light["J_ph"] / 10.0)
        # WP4: Sanity assertion
        assert (
            op["STH"] <= 100.0 + 1e-6
        ), f"STH={op['STH']:.4f}% > 100% at P={P:.0f} W/m²"

    results = {
        "suns": suns,
        "P_solar": P_values,
        "STH": np.array(STH_vals),
        "J_ph": np.array(J_ph_vals),
    }

    if verbose:
        for s, sth, j in zip(suns, STH_vals, J_ph_vals):
            print(f"  {s:3.0f}× sun: STH = {sth:.4f}%, J_ph = {j:.2f} mA/cm²")

    return results


# =============================================================================
# Visualization
# =============================================================================
def plot_results(voltage_results, irradiance_results, verbose=True):
    """Generate Phase 7 parametric plots."""
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---- 1: J-V curve ----
    ax = axes[0, 0]
    ax.plot(
        voltage_results["voltages"],
        voltage_results["J_op"],
        linewidth=2,
        color="#2E86AB",
    )
    ax.set_xlabel("V_applied (V)")
    ax.set_ylabel("J_op (mA/cm²)")
    ax.set_title("J-V Curve")
    ax.set_ylim(bottom=0)

    # ---- 2: STH vs voltage ----
    ax = axes[0, 1]
    ax.plot(
        voltage_results["voltages"],
        voltage_results["STH"],
        linewidth=2,
        color="#C73E1D",
    )
    ax.set_xlabel("V_applied (V)")
    ax.set_ylabel("STH (%)")
    ax.set_title("STH vs. Voltage")
    idx = np.argmax(voltage_results["STH"])
    ax.plot(
        voltage_results["voltages"][idx],
        voltage_results["STH"][idx],
        "*",
        markersize=15,
        color="gold",
        markeredgecolor="black",
    )
    ax.set_ylim(bottom=0)

    # ---- 3: η_F vs voltage ----
    ax = axes[1, 0]
    ax.plot(
        voltage_results["voltages"],
        voltage_results["eta_F"],
        linewidth=2,
        color="#264653",
    )
    ax.set_xlabel("V_applied (V)")
    ax.set_ylabel("η_F (%)")
    ax.set_title("Faradaic Efficiency vs. Voltage")
    ax.set_ylim(0, max(np.max(voltage_results["eta_F"]) * 1.5, 5))

    # ---- 4: Irradiance study ----
    ax = axes[1, 1]
    ax.semilogx(
        irradiance_results["suns"],
        irradiance_results["J_ph"],
        "o-",
        linewidth=2,
        color="#2A9D8F",
    )
    ax.set_xlabel("Solar Concentration (suns)")
    ax.set_ylabel("J_ph (mA/cm²)")
    ax.set_title("Photocurrent vs. Concentration")

    fig.suptitle(
        "PEC Reactor — Analytical Parametric Sweep (In₀.₂Ga₀.₈N / Seawater)",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "phase7_parametric_3d")
    plt.close("all")

    if verbose:
        print("  ✓ Phase 7 parametric plots saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    print()
    v_results = voltage_sweep(verbose=True)
    i_results = irradiance_sweep(verbose=True)
    plot_results(v_results, i_results, verbose=True)

    save_data(
        "phase7_parametric_3d",
        voltages=v_results["voltages"],
        STH_voltage=v_results["STH"],
        eta_F_voltage=v_results["eta_F"],
        J_op_voltage=v_results["J_op"],
        suns=i_results["suns"],
        STH_irradiance=i_results["STH"],
        J_ph_irradiance=i_results["J_ph"],
    )

    print("\n" + "=" * 60)
    print("Phase 7 Complete! Parametric studies done.")
    idx = np.argmax(v_results["STH"])
    print(
        f"  Best STH: {v_results['STH'][idx]:.4f}% at V = {v_results['voltages'][idx]:.2f}V"
    )
    print("=" * 60)
