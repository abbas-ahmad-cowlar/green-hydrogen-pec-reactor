"""
Step 4: Coupled 1D PEC Model for In₀.₂Ga₀.₈N / Seawater
==========================================================
Milestone 1 · Phase 1 (1D Electrode Model — Final)

Self-consistently couples the three physics steps:
    Step 1: Light absorption → G(x) generation rate profile
    Step 2: Charge transport → J_ph(V) photocurrent vs voltage
    Step 3: Electrochemistry → V_cell(J) required voltage for current J

Operating point determination:
    The PEC cell operates where the photocurrent supply J_ph(V)
    matches the electrochemical demand. For a 2-electrode PEC-E
    cell (InGaN photoanode + Pt cathode), the photocurrent at
    each anode potential V_a must equal the total cell current.

    The operating point (J_op, V_op) is found by sweeping
    the anode potential and matching J_ph to the electrochemical
    cell current at each V_a.

STH efficiency:
    STH = (J_op x 1.23 V x eta_F) / P_solar
    where eta_F is the OER Faradaic efficiency at the operating point.

Parametric studies:
    - Irradiance: 100 to 1000 W/m2
    - Thickness: 50 to 1000 nm
    - Temperature: 25 to 60 C

Usage:
    python milestone1/step4_coupled_1d.py

Output:
    - results/plots/step4_coupled_jv.{png,pdf}
    - results/plots/step4_operating_point.{png,pdf}
    - results/plots/step4_sth_efficiency.{png,pdf}
    - results/plots/step4_parametric.{png,pdf}
    - results/data/step4_results.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from config import SEMI, ELEC, OPS
from milestone1.step2_charge_transport import run_step2
from milestone1.step3_electrochemistry import (
    oer_current,
    cer_current,
    faradaic_efficiency_oer,
)
from utils import setup_plotting, save_figure, save_data, ensure_dirs

# ============================================================
# Coupled J-V Curve
# ============================================================


def coupled_jv_curve(
    V_anode_range: np.ndarray | None = None,
    T: float = 298.15,
    P_solar: float = 1000.0,
    thickness: float | None = None,
    verbose: bool = True,
) -> dict:
    """
    Compute the coupled PEC J-V curve.

    For each anode potential V_a:
        1. Get photocurrent J_ph(V_a) from Step 2 (Gartner model)
        2. Get electrochemical currents j_OER(V_a), j_CER(V_a)
        3. The actual operating current is limited by the smaller of
           photocurrent supply and electrochemical demand

    This produces the characteristic PEC J-V curve where photocurrent
    saturates at high bias (limited by light absorption) and drops
    at low bias (limited by electrochemical overpotential).

    Args:
        V_anode_range: Anode potential sweep [V vs RHE].
        T: Temperature [K].
        P_solar: Solar irradiance [W/m2].
        thickness: Electrode thickness [m] override.
        verbose: Print progress.

    Returns:
        Dictionary with coupled results.
    """
    if V_anode_range is None:
        V_anode_range = np.linspace(0, 2.0, 50)

    L = thickness or SEMI.thickness
    J_ph_arr = np.zeros_like(V_anode_range)
    J_oer_arr = np.zeros_like(V_anode_range)
    J_cer_arr = np.zeros_like(V_anode_range)
    J_total_arr = np.zeros_like(V_anode_range)
    eta_F_arr = np.zeros_like(V_anode_range)

    if verbose:
        print(f"\n  Computing coupled J-V ({len(V_anode_range)} points)...")

    for i, V_a in enumerate(V_anode_range):
        # Step 2: photocurrent at this voltage
        res2 = run_step2(
            V_applied=V_a, T=T, P_solar=P_solar, thickness=L, verbose=False
        )
        J_ph = res2["J_surface"]

        # Step 3: electrochemical currents at this anode potential
        j_oer = max(0, float(oer_current(V_a, T)))
        j_cer = max(0, float(cer_current(V_a, T)))
        j_electrochem = j_oer + j_cer

        # The operating current is the minimum of supply and demand
        # Photocurrent provides the electrons; electrochemistry consumes them
        J_op = min(abs(J_ph), j_electrochem) if j_electrochem > 0 else 0

        J_ph_arr[i] = J_ph
        J_oer_arr[i] = j_oer
        J_cer_arr[i] = j_cer
        J_total_arr[i] = J_op
        eta_F_arr[i] = faradaic_efficiency_oer(np.array([j_oer]), np.array([j_cer]))[0]

    return {
        "V_anode": V_anode_range,
        "J_ph": J_ph_arr,
        "J_oer": J_oer_arr,
        "J_cer": J_cer_arr,
        "J_operating": J_total_arr,
        "eta_F": eta_F_arr,
        "T": T,
        "P_solar": P_solar,
        "thickness": L,
    }


# ============================================================
# Operating Point and STH
# ============================================================


def find_operating_point(coupled_results: dict) -> dict:
    """
    Find the operating point of the PEC cell.

    The operating point is where the actual current is maximized,
    which corresponds to the optimal balance between photocurrent
    supply and electrochemical demand.

    STH = (J_op x 1.23 V x eta_F) / P_solar

    Args:
        coupled_results: Output from coupled_jv_curve().

    Returns:
        Dictionary with operating point parameters.
    """
    J_op = coupled_results["J_operating"]
    V = coupled_results["V_anode"]
    eta_F = coupled_results["eta_F"]
    P_solar = coupled_results["P_solar"]

    # Find the voltage where J_operating is maximum
    idx_max = np.argmax(J_op)
    J_operating = J_op[idx_max]
    V_operating = V[idx_max]
    eta_F_op = eta_F[idx_max]

    # STH efficiency: STH = (J_op * 1.23 * eta_F) / P_solar
    E_thermo = 1.23  # Thermodynamic water splitting potential [V]
    STH = (J_operating * E_thermo * eta_F_op) / P_solar

    return {
        "J_op": J_operating,
        "V_op": V_operating,
        "eta_F_op": eta_F_op,
        "STH": STH,
        "idx": idx_max,
    }


# ============================================================
# Parametric Studies
# ============================================================


def parametric_study(verbose: bool = True) -> dict:
    """
    Run parametric studies varying irradiance, thickness, and temperature.

    Studies:
        1. Irradiance: 100 to 1000 W/m2 (8 points)
        2. Thickness: 50 to 1000 nm (8 points)
        3. Temperature: 298 to 333 K (25 to 60 C, 6 points)

    For each parameter value, finds the operating point and STH.

    Args:
        verbose: Print progress.

    Returns:
        Dictionary with parametric study results.
    """
    V_sweep = np.linspace(0, 2.0, 30)  # Coarser grid for speed

    # ---- Study 1: Irradiance ----
    irradiances = np.array([100, 200, 400, 600, 800, 1000])
    sth_vs_irrad = np.zeros_like(irradiances, dtype=float)
    jop_vs_irrad = np.zeros_like(irradiances, dtype=float)

    if verbose:
        print("\n  Parametric: Irradiance sweep...")
    for i, P in enumerate(irradiances):
        cr = coupled_jv_curve(V_sweep, P_solar=float(P), verbose=False)
        op = find_operating_point(cr)
        sth_vs_irrad[i] = op["STH"]
        jop_vs_irrad[i] = op["J_op"]
        if verbose:
            print(
                f"    P={P:5.0f} W/m2: J_op={op['J_op']/10:.2f} mA/cm2, STH={op['STH']:.2%}"
            )

    # ---- Study 2: Thickness ----
    thicknesses = np.array([50, 100, 200, 300, 500, 750, 1000]) * 1e-9
    sth_vs_thick = np.zeros(len(thicknesses))
    jop_vs_thick = np.zeros(len(thicknesses))

    if verbose:
        print("\n  Parametric: Thickness sweep...")
    for i, L in enumerate(thicknesses):
        cr = coupled_jv_curve(V_sweep, thickness=float(L), verbose=False)
        op = find_operating_point(cr)
        sth_vs_thick[i] = op["STH"]
        jop_vs_thick[i] = op["J_op"]
        if verbose:
            print(
                f"    L={L*1e9:5.0f} nm: J_op={op['J_op']/10:.2f} mA/cm2, STH={op['STH']:.2%}"
            )

    # ---- Study 3: Temperature ----
    temperatures = np.array([298.15, 308.15, 318.15, 328.15, 333.15])
    sth_vs_temp = np.zeros(len(temperatures))
    jop_vs_temp = np.zeros(len(temperatures))

    if verbose:
        print("\n  Parametric: Temperature sweep...")
    for i, T_val in enumerate(temperatures):
        cr = coupled_jv_curve(V_sweep, T=float(T_val), verbose=False)
        op = find_operating_point(cr)
        sth_vs_temp[i] = op["STH"]
        jop_vs_temp[i] = op["J_op"]
        if verbose:
            print(
                f"    T={T_val-273.15:4.0f} C: J_op={op['J_op']/10:.2f} mA/cm2, STH={op['STH']:.2%}"
            )

    return {
        "irradiances": irradiances,
        "sth_vs_irrad": sth_vs_irrad,
        "jop_vs_irrad": jop_vs_irrad,
        "thicknesses": thicknesses,
        "sth_vs_thick": sth_vs_thick,
        "jop_vs_thick": jop_vs_thick,
        "temperatures": temperatures,
        "sth_vs_temp": sth_vs_temp,
        "jop_vs_temp": jop_vs_temp,
    }


# ============================================================
# Visualization
# ============================================================


def plot_results(coupled: dict, op: dict, param: dict) -> None:
    """
    Generate all Step 4 plots (4 total).

    Args:
        coupled: Output from coupled_jv_curve().
        op: Output from find_operating_point().
        param: Output from parametric_study().
    """
    plt = setup_plotting()
    ensure_dirs()

    V = coupled["V_anode"]
    J_ph_mA = coupled["J_ph"] / 10
    J_oer_mA = coupled["J_oer"] / 10
    J_cer_mA = coupled["J_cer"] / 10
    J_op_mA = coupled["J_operating"] / 10

    # ---- Plot 1: Coupled J-V Curves ----
    fig1, ax1 = plt.subplots(figsize=(10, 7))
    ax1.plot(V, J_ph_mA, linewidth=2, color="#2E86AB", label="Photocurrent (Step 2)")
    ax1.plot(
        V,
        J_oer_mA + J_cer_mA,
        linewidth=2,
        color="#C73E1D",
        label="Electrochem. demand (OER+CER)",
    )
    ax1.plot(V, J_op_mA, "--", linewidth=2.5, color="black", label="Operating current")

    # Mark operating point
    ax1.plot(
        op["V_op"],
        op["J_op"] / 10,
        "o",
        markersize=12,
        color="#E76F51",
        zorder=5,
        label=f'Op. point ({op["J_op"]/10:.2f} mA/cm2)',
    )

    ax1.set_xlabel("Anode Potential (V vs RHE)")
    ax1.set_ylabel("Current Density (mA/cm2)")
    ax1.set_title("Coupled PEC J-V: In0.2Ga0.8N / Seawater")
    ax1.legend(loc="best")
    ax1.set_xlim(0, 2.0)
    ax1.set_ylim(bottom=0)
    save_figure(fig1, "step4_coupled_jv")

    # ---- Plot 2: Operating Point Detail ----
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: J-V with Faradaic efficiency overlay
    ax2a.plot(V, J_op_mA, linewidth=2, color="#2E86AB", label="J_operating")
    ax2a.fill_between(
        V,
        0,
        J_op_mA * coupled["eta_F"],
        alpha=0.3,
        color="#44BBA4",
        label="Useful (OER only)",
    )
    ax2a.set_xlabel("Anode Potential (V vs RHE)")
    ax2a.set_ylabel("Current Density (mA/cm2)")
    ax2a.set_title("Operating Current & Faradaic Efficiency")
    ax2a.set_xlim(0, 2.0)
    ax2a.set_ylim(bottom=0)
    ax2a.legend()

    # Right: STH efficiency table
    ax2b.axis("off")
    table_data = [
        ["Parameter", "Value"],
        ["J_operating", f'{op["J_op"]/10:.2f} mA/cm2'],
        ["V_operating", f'{op["V_op"]:.2f} V vs RHE'],
        ["Faradaic eff.", f'{op["eta_F_op"]:.1%}'],
        ["STH efficiency", f'{op["STH"]:.2%}'],
        ["P_solar", f'{coupled["P_solar"]:.0f} W/m2'],
        ["Thickness", f'{coupled["thickness"]*1e9:.0f} nm'],
    ]
    table = ax2b.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    ax2b.set_title("PEC Cell Performance", fontsize=14, pad=20)

    fig2.tight_layout()
    save_figure(fig2, "step4_operating_point")

    # ---- Plot 3: STH Efficiency Summary ----
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    # Bar chart of STH at different conditions
    conditions = [
        "AM1.5G\n1000 W/m\u00b2",
        "Kenya\n850 W/m\u00b2",
        "200 nm\nfilm",
        "500 nm\nfilm",
        "25\u00b0C",
        "60\u00b0C",
    ]
    sth_values = [
        param["sth_vs_irrad"][-1],  # 1000 W/m2
        param["sth_vs_irrad"][np.argmin(np.abs(param["irradiances"] - 800))],
        param["sth_vs_thick"][np.argmin(np.abs(param["thicknesses"] - 200e-9))],
        param["sth_vs_thick"][np.argmin(np.abs(param["thicknesses"] - 500e-9))],
        param["sth_vs_temp"][0],  # 25C
        param["sth_vs_temp"][-1],  # 60C
    ]
    colors = ["#2E86AB", "#264653", "#C73E1D", "#E76F51", "#44BBA4", "#E9C46A"]
    bars = ax3.bar(
        conditions,
        [s * 100 for s in sth_values],
        color=colors,
        width=0.6,
        edgecolor="white",
        linewidth=0.5,
    )
    ax3.set_ylabel("STH Efficiency (%)")
    ax3.set_title(
        "Solar-to-Hydrogen Efficiency Under Various Conditions", fontsize=13, pad=15
    )
    max_sth = max(sth_values) * 100 if max(sth_values) > 0 else 0.05
    ax3.set_ylim(0, max_sth * 1.5)
    for bar, val in zip(bars, sth_values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_sth * 0.03,
            f"{val:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax3.tick_params(axis="x", labelsize=10)
    fig3.tight_layout()
    save_figure(fig3, "step4_sth_efficiency")

    # ---- Plot 4: Parametric Study ----
    fig4, (ax4a, ax4b, ax4c) = plt.subplots(1, 3, figsize=(16, 5))

    # Irradiance
    ax4a.plot(
        param["irradiances"],
        param["sth_vs_irrad"] * 100,
        "o-",
        linewidth=2,
        markersize=6,
        color="#2E86AB",
    )
    ax4a.set_xlabel("Solar Irradiance (W/m2)")
    ax4a.set_ylabel("STH Efficiency (%)")
    ax4a.set_title("vs. Irradiance")

    # Thickness
    ax4b.plot(
        param["thicknesses"] * 1e9,
        param["sth_vs_thick"] * 100,
        "o-",
        linewidth=2,
        markersize=6,
        color="#C73E1D",
    )
    ax4b.set_xlabel("Film Thickness (nm)")
    ax4b.set_ylabel("STH Efficiency (%)")
    ax4b.set_title("vs. Thickness")

    # Temperature
    ax4c.plot(
        param["temperatures"] - 273.15,
        param["sth_vs_temp"] * 100,
        "o-",
        linewidth=2,
        markersize=6,
        color="#44BBA4",
    )
    ax4c.set_xlabel("Temperature (C)")
    ax4c.set_ylabel("STH Efficiency (%)")
    ax4c.set_title("vs. Temperature")

    fig4.suptitle("Parametric Sensitivity: In0.2Ga0.8N PEC Cell", fontsize=14, y=1.02)
    fig4.tight_layout()
    save_figure(fig4, "step4_parametric")

    plt.close("all")
    print("\n  All 4 Step 4 plots saved to results/plots/")


# ============================================================
# Entry Point
# ============================================================


def run_step4(verbose: bool = True) -> dict:
    """
    Run the complete coupled 1D PEC simulation.

    Executes the full coupling of Steps 1-3, finds the operating
    point, computes STH efficiency, and runs parametric studies.

    Args:
        verbose: Print detailed output.

    Returns:
        Dictionary with all Step 4 results.
    """
    if verbose:
        print("=" * 60)
        print("Step 4: Coupled 1D PEC Model (In0.2Ga0.8N / Seawater)")
        print("=" * 60)
        print(f"  Material:    In0.2Ga0.8N (x = {SEMI.x_indium})")
        print(f"  E_g:         {SEMI.effective_bandgap:.3f} eV")
        print(f"  Thickness:   {SEMI.thickness * 1e9:.0f} nm")
        print(f"  Irradiance:  {OPS.irradiance:.0f} W/m2")
        print(f"  Electrolyte: Seawater (pH {ELEC.pH})")

    # ---- Step A: Coupled J-V curve ----
    V_sweep = np.linspace(0, 2.0, 50)
    coupled = coupled_jv_curve(V_sweep, verbose=verbose)

    # ---- Step B: Find operating point ----
    op = find_operating_point(coupled)

    if verbose:
        print("\n--- Operating Point ---")
        print(f"  J_operating:   {op['J_op'] / 10:.2f} mA/cm2")
        print(f"  V_operating:   {op['V_op']:.2f} V vs RHE")
        print(f"  Faradaic eff.: {op['eta_F_op']:.1%}")
        print(f"  STH:           {op['STH']:.2%}")

        # Validation
        print("\n--- Validation ---")
        sth_max_theoretical = 1.23 / SEMI.effective_bandgap
        status = "PASS" if 0 < op["STH"] < sth_max_theoretical else "CHECK"
        print(f"  STH < theoretical max ({sth_max_theoretical:.1%}): {status}")
        print(
            f"  STH in expected range (0-15%): "
            f"{'PASS' if 0 <= op['STH'] <= 0.15 else 'CHECK'}"
        )

    # ---- Step C: Parametric studies ----
    if verbose:
        print("\n--- Parametric Studies ---")
    param = parametric_study(verbose=verbose)

    return {
        "coupled": coupled,
        "operating_point": op,
        "parametric": param,
    }


if __name__ == "__main__":
    print()

    results = run_step4(verbose=True)

    # Save data
    coupled = results["coupled"]
    op = results["operating_point"]
    param = results["parametric"]

    save_data(
        "step4_results",
        V_anode=coupled["V_anode"],
        J_ph=coupled["J_ph"],
        J_operating=coupled["J_operating"],
        J_op=np.array([op["J_op"]]),
        V_op=np.array([op["V_op"]]),
        STH=np.array([op["STH"]]),
        eta_F_op=np.array([op["eta_F_op"]]),
        irradiances=param["irradiances"],
        sth_vs_irrad=param["sth_vs_irrad"],
        thicknesses=param["thicknesses"],
        sth_vs_thick=param["sth_vs_thick"],
        temperatures=param["temperatures"],
        sth_vs_temp=param["sth_vs_temp"],
    )

    # Generate plots
    plot_results(coupled, op, param)

    print("\n" + "=" * 60)
    print("Step 4 Complete!")
    print(f"  STH Efficiency:  {op['STH']:.2%}")
    print(f"  J_operating:     {op['J_op'] / 10:.2f} mA/cm2")
    print(f"  V_operating:     {op['V_op']:.2f} V vs RHE")
    print(f"  Faradaic eff.:   {op['eta_F_op']:.1%}")
    print("  Plots:           4 saved to results/plots/")
    print("  Data:            results/data/step4_results.npz")
    print("=" * 60)
