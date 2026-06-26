"""
Phase 3: 3D Electrochemistry
================================
Milestone 2 · 3D-Step 3

Butler-Volmer kinetics for 3 competing reactions at the electrode surfaces.

Physics:
    At the photoanode (z = H):
        OER: 4 OH⁻ → O₂ + 2H₂O + 4e⁻   (E⁰ = 1.23 V, j₀ = 1e-3 A/m²)
        CER: 2 Cl⁻ → Cl₂ + 2e⁻          (E⁰ = 1.36 V, j₀ = 0.1 A/m²)

    At the cathode (z = 0):
        HER: 2H₂O + 2e⁻ → H₂ + 2OH⁻   (E⁰ = 0.0 V, j₀ = 10 A/m²)

    Butler-Volmer:
        j = j₀ · [exp(α_a·F·η/RT) - exp(-α_c·F·η/RT)]

    Using BULK concentrations per M1 Lesson #2 (no surface interpolation
    artifacts — Cl⁻ depletion < 0.004% of supply validates this choice).

    Faradaic efficiency:
        η_F = j_OER / (j_OER + j_CER) ≈ 1.24% (M1 baseline)

Usage:
    python3 milestone2/phase3_electrochemistry_3d.py  (Windows or WSL2)

Output:
    results/plots/phase3_jv_curve_3d.{png,pdf}
    results/plots/phase3_overpotential_3d.{png,pdf}
    results/data/phase3_electrochemistry_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.optimize import brentq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONST, OER, HER, CER, OPS
from milestone2.phase2_light_3d import compute_photocurrent_map


# =============================================================================
# Butler-Volmer Current Densities (bulk concentrations)
# =============================================================================
def butler_volmer(
    eta: float, j0: float, alpha_a: float, alpha_c: float, T: float = 298.15
) -> float:
    """
    Standard Butler-Volmer current density.

    j = j₀ · [exp(α_a·F·η/RT) - exp(-α_c·F·η/RT)]

    Args:
        eta: Overpotential [V].
        j0: Exchange current density [A/m²].
        alpha_a: Anodic transfer coefficient.
        alpha_c: Cathodic transfer coefficient.
        T: Temperature [K].

    Returns:
        j: Current density [A/m²].
    """
    F = CONST.F
    RT = CONST.R * T
    return j0 * (np.exp(alpha_a * F * eta / RT) - np.exp(-alpha_c * F * eta / RT))


def compute_currents(
    eta_anode: float, eta_cathode: float, T: float = 298.15, verbose: bool = False
) -> dict:
    """
    Compute electrode current densities at bulk concentrations.

    Args:
        eta_anode: Anode overpotential [V].
        eta_cathode: Cathode overpotential [V] (negative for cathodic).
        T: Temperature [K].
        verbose: Print values.

    Returns:
        dict with j_OER, j_CER, j_HER, eta_F, j_total.
    """
    # CER has different equilibrium potential
    eta_OER = eta_anode
    eta_CER = eta_anode - (CER.E0 - OER.E0)

    j_OER = butler_volmer(eta_OER, OER.j0, OER.alpha_a, OER.alpha_c, T)
    j_CER = butler_volmer(eta_CER, CER.j0, CER.alpha_a, CER.alpha_c, T)
    j_HER = butler_volmer(eta_cathode, HER.j0, HER.alpha_a, HER.alpha_c, T)

    j_total_anode = abs(j_OER) + abs(j_CER)
    eta_F = abs(j_OER) / max(j_total_anode, 1e-20)

    if verbose:
        print(f"    j_OER:   {j_OER:.4e} A/m²")
        print(f"    j_CER:   {j_CER:.4e} A/m²")
        print(f"    j_HER:   {j_HER:.4e} A/m²")
        print(f"    η_F:     {eta_F*100:.2f}%")

    return {
        "j_OER": j_OER,
        "j_CER": j_CER,
        "j_HER": j_HER,
        "eta_F": eta_F,
        "j_total_anode": j_total_anode,
        "eta_OER": eta_OER,
        "eta_CER": eta_CER,
    }


def _solve_cathode_eta(J_target: float, T: float = 298.15) -> float:
    """
    Find cathode overpotential such that |j_HER(eta_c)| = J_target.

    Uses Brent root-finding on the Butler-Volmer HER equation.
    This enforces charge balance: total cathodic current = total anodic current.

    Args:
        J_target: Target absolute cathodic current [A/m²].
        T: Temperature [K].

    Returns:
        eta_cathode [V] (negative for cathodic operation).
    """
    if J_target <= 1e-20:
        return 0.0

    def residual(eta_c):
        j_her = butler_volmer(eta_c, HER.j0, HER.alpha_a, HER.alpha_c, T)
        return abs(j_her) - J_target

    try:
        # HER: eta_c is negative (cathodic). Sweep from -2V to 0.
        return brentq(residual, -2.0, 0.0, xtol=1e-12)
    except ValueError:
        # Fallback: Tafel approximation for large cathodic overpotential
        f = CONST.F / (CONST.R * T)
        return -np.log(J_target / HER.j0) / (HER.alpha_c * f)


# =============================================================================
# Operating Point Calculation (Self-Consistent, Photocurrent-Limited)
# =============================================================================
def _find_operating_point_at_voltage(
    J_ph: float, V_applied: float, T: float = 298.15
) -> dict:
    """
    Find the self-consistent operating point at a given V_applied.

    Sweeps the anode potential V_a from 0 to V_applied and finds where
    the photocurrent supply J_ph(V_a) matches the electrochemical demand
    J_electrochem(V_a). The operating current is the minimum of the two:

        J_op = min(J_ph, J_electrochem)

    This mirrors the M1 step4_coupled_1d.py:117 pattern.

    Args:
        J_ph: Photocurrent from Phase 2 Gärtner model [A/m²].
        V_applied: Total applied cell voltage [V].
        T: Temperature [K].

    Returns:
        dict with J_op, eta_anode, eta_cathode, j_OER, j_CER, j_HER, eta_F.
    """
    E_cell_thermo = OER.E0 - HER.E0  # ~1.23 V

    # Sweep anode overpotential to find the operating point
    # The total overpotential budget is V_applied - E_cell_thermo
    eta_total = V_applied - E_cell_thermo
    if eta_total <= 0:
        # Below thermodynamic threshold — no reaction
        return {
            "J_op": 0.0,
            "eta_anode": 0.0,
            "eta_cathode": 0.0,
            "j_OER": 0.0,
            "j_CER": 0.0,
            "j_HER": 0.0,
            "eta_F": 0.0,
            "j_total_anode": 0.0,
        }

    # Sweep anode overpotential fraction: η_anode ∈ [0, η_total]
    # For each η_anode, η_cathode = -(η_total - η_anode)
    n_points = 200
    eta_a_arr = np.linspace(0, eta_total, n_points)

    best_J_op = 0.0
    best_result = None

    for eta_a in eta_a_arr:
        eta_c = -(eta_total - eta_a)  # Remaining goes to cathode (negative)

        echem = compute_currents(eta_a, eta_c, T, verbose=False)
        j_electrochem = echem["j_total_anode"]  # |j_OER| + |j_CER|

        # Operating current: limited by the smaller of supply and demand
        # Photocurrent provides electrons; electrochemistry consumes them
        J_op = min(abs(J_ph), j_electrochem) if j_electrochem > 0 else 0.0

        if J_op > best_J_op:
            best_J_op = J_op
            best_result = {
                "J_op": J_op,
                "eta_anode": eta_a,
                "eta_cathode": eta_c,
                "j_OER": echem["j_OER"],
                "j_CER": echem["j_CER"],
                "j_HER": echem["j_HER"],
                "eta_F": echem["eta_F"],
                "j_total_anode": j_electrochem,
            }

    if best_result is None:
        best_result = {
            "J_op": 0.0,
            "eta_anode": 0.0,
            "eta_cathode": 0.0,
            "j_OER": 0.0,
            "j_CER": 0.0,
            "j_HER": 0.0,
            "eta_F": 0.0,
            "j_total_anode": 0.0,
        }

    # ---- CHARGE BALANCE: re-solve cathode to match operating current ----
    # The anode sweep finds J_op = min(J_ph, j_electrochem), but the
    # cathode overpotential from the sweep is NOT consistent with J_op.
    # We must find eta_cathode_balanced such that |j_HER| = J_op.
    J_op = best_result["J_op"]
    if J_op > 1e-20:
        eta_c_balanced = _solve_cathode_eta(J_op, T)
        j_HER_balanced = butler_volmer(
            eta_c_balanced, HER.j0, HER.alpha_a, HER.alpha_c, T
        )
        best_result["eta_cathode"] = eta_c_balanced
        best_result["j_HER"] = j_HER_balanced

    return best_result


def compute_operating_point(
    light_results: dict = None,
    V_applied: float = 1.8,
    T: float = None,
    verbose: bool = True,
) -> dict:
    """
    Compute the self-consistent operating point of the 3D PEC cell.

    The operating current is photocurrent-limited:
        J_op = min(J_ph, J_electrochem)

    This prevents the physically impossible case of STH > 100% that
    occurred with the previous hardcoded 70/30 overpotential split.

    The anode overpotential is found by sweeping η_anode over the
    available overpotential budget and finding the split that maximizes
    J_op (matching M1 step4_coupled_1d.py:117).

    Args:
        light_results: Output from Phase 2 or computed fresh.
        V_applied: Applied voltage [V].
        T: Temperature [K]. None → OPS.T.
        verbose: Print info.

    Returns:
        dict with operating current, overpotentials, STH.
    """
    T_val = T if T is not None else OPS.T

    if light_results is None:
        light_results = compute_photocurrent_map(verbose=False)

    J_ph = light_results["J_ph"]

    if verbose:
        print("=" * 60)
        print("Phase 3: 3D Electrochemistry (InGaN / Seawater)")
        print("=" * 60)
        print(f"  V_applied: {V_applied:.2f} V")
        print(f"  T:         {T_val - 273.15:.1f}°C")
        print(f"  J_ph:      {J_ph:.1f} A/m² ({J_ph/10:.2f} mA/cm²)")

    # ---- Self-consistent operating point (photocurrent-limited) ----
    op = _find_operating_point_at_voltage(J_ph, V_applied, T_val)

    E_cell_thermo = OER.E0 - HER.E0  # ~1.23 V
    eta_anode = op["eta_anode"]
    eta_cathode = op["eta_cathode"]

    if verbose:
        eta_total = V_applied - E_cell_thermo
        print("\n  Voltage breakdown:")
        print(f"    E_cell (thermo): {E_cell_thermo:.3f} V")
        print(f"    η_total:         {eta_total:.3f} V")
        print(f"    η_anode:         {eta_anode:.3f} V")
        print(f"    η_cathode:       {eta_cathode:.3f} V")

    # ---- Electrode currents at the operating point ----
    if verbose:
        print("\n  Electrode currents (bulk concentrations):")

    echem = compute_currents(eta_anode, eta_cathode, T_val, verbose=verbose)

    # ---- Operating current: photocurrent-limited ----
    j_OER = echem["j_OER"]
    j_CER = echem["j_CER"]
    J_op = op["J_op"]

    # ---- Charge-balanced HER from the root-find (WP2) ----
    # j_HER is already balanced to J_op via _solve_cathode_eta()
    j_HER_balanced = op["j_HER"]  # |j_HER_balanced| ≈ J_op

    # ---- HARD SANITY ASSERTIONS ----
    assert J_op <= abs(J_ph) + 1e-10, (
        f"J_op={J_op:.4e} A/m² exceeds photocurrent limit J_ph={J_ph:.4e} A/m². "
        f"Physics violation: operating current cannot exceed photocurrent supply."
    )

    # ---- Species fluxes at electrodes [mol/(m²·s)] ----
    # Scale fluxes by operating current fraction (photocurrent-limited)
    F_const = CONST.F
    j_electrochem = echem["j_total_anode"]
    # Fraction of electrochemical demand that is actually supplied
    scale = J_op / max(j_electrochem, 1e-30) if j_electrochem > 0 else 0.0
    scale = min(scale, 1.0)  # Can't exceed BV prediction

    # Scaled OER/CER currents at operating point
    j_OER_op = abs(j_OER) * scale
    j_CER_op = abs(j_CER) * scale
    j_HER_op = abs(j_HER_balanced)  # Balanced to J_op

    # ---- CHARGE BALANCE ASSERTION (WP2, Finding C3) ----
    if J_op > 1e-10:
        j_anode_total = j_OER_op + j_CER_op
        charge_imbalance = abs(j_HER_op - j_anode_total) / J_op
        assert charge_imbalance < 0.01, (
            f"Charge imbalance: |j_HER|={j_HER_op:.4e}, "
            f"|j_anode|={j_anode_total:.4e}, "
            f"imbalance={charge_imbalance:.2%} (must be <1%)"
        )

    # Flux convention: j/F gives mol/(m²·s) per electron transferred.
    # For OER (4e⁻ per 4 OH⁻): flux_OH = j_OER/F  (1 OH⁻ per e⁻)
    # For CER (2e⁻ per 2 Cl⁻): flux_Cl = j_CER/F  (1 Cl⁻ per e⁻)
    # For HER (2e⁻ per 1 H₂):  flux_H2 = j_HER/(2F)
    flux_anode = {
        "OH": -j_OER_op / F_const,  # Consumed by OER
        "Cl": -j_CER_op / F_const,  # Consumed by CER
        "O2": j_OER_op / (4 * F_const),  # Produced by OER
        "H2": 0.0,  # Not at anode
        "Cl2": j_CER_op / (2 * F_const),  # Produced by CER
    }
    flux_cathode = {
        "OH": j_HER_op / F_const,  # Produced by HER (charge-balanced)
        "Cl": 0.0,
        "O2": 0.0,
        "H2": j_HER_op / (2 * F_const),  # Produced by HER (charge-balanced)
        "Cl2": 0.0,
    }

    # ---- STH efficiency (photocurrent-limited) ----
    E_thermo = 1.23  # V (Gibbs free energy ΔG°/nF — standard DOE STH convention)
    # Only the OER fraction of J_op produces useful H₂
    J_useful = j_OER_op  # OER current at operating point
    P_H2 = J_useful * E_thermo
    P_solar = OPS.irradiance if T is None else OPS.irradiance
    STH = P_H2 / max(P_solar, 1e-20) * 100

    # ---- HARD SANITY ASSERTION: STH ≤ 100% ----
    assert STH <= 100.0 + 1e-6, (
        f"STH={STH:.4f}% exceeds theoretical maximum of 100%. "
        f"J_op={J_op:.4e}, J_ph={J_ph:.4e}, j_OER_op={j_OER_op:.4e}"
    )

    if verbose:
        print("\n  --- Performance (photocurrent-limited, charge-balanced) ---")
        print(f"  J_op:          {J_op:.4e} A/m² ({J_op/10:.4f} mA/cm²)")
        print(f"  J_ph (limit):  {J_ph:.4e} A/m² ({J_ph/10:.4f} mA/cm²)")
        print(f"  j_OER (op):    {j_OER_op:.4e} A/m²")
        print(f"  j_CER (op):    {j_CER_op:.4e} A/m²")
        print(f"  j_HER (op):    {j_HER_op:.4e} A/m² (charge-balanced)")
        print(f"  η_F (OER):     {echem['eta_F']*100:.2f}%")
        print(f"  STH:           {STH:.4f}%")
        print(f"  J_op ≤ J_ph:   {'PASS' if J_op <= abs(J_ph) + 1e-10 else 'FAIL'}")
        print(f"  STH ≤ 100%:    {'PASS' if STH <= 100.0 else 'FAIL'}")
        if J_op > 1e-10:
            print(
                f"  Charge bal:    {'PASS' if charge_imbalance < 0.01 else 'FAIL'} (imbalance={charge_imbalance:.4%})"
            )
        print("\n  Species fluxes (anode):")
        for sp, f in flux_anode.items():
            print(f"    {sp}: {f:.4e} mol/(m²·s)")
        print("  Species fluxes (cathode, charge-balanced):")
        for sp, f in flux_cathode.items():
            if f != 0.0:
                print(f"    {sp}: {f:.4e} mol/(m²·s)")

    # ---- Surface maps (uniform at standalone) ----
    Ny, Nx = light_results["J_ph_map"].shape
    j_OER_map = np.full((Ny, Nx), j_OER_op)
    j_CER_map = np.full((Ny, Nx), j_CER_op)
    eta_F_map = np.full((Ny, Nx), echem["eta_F"])

    return {
        "j_OER": j_OER_op,
        "j_CER": j_CER_op,
        "j_HER": -j_HER_op,  # Negative convention for cathodic current
        "eta_F": echem["eta_F"],
        "STH": STH,
        "J_op": J_op,
        "J_ph": J_ph,
        "eta_anode": eta_anode,
        "eta_cathode": op["eta_cathode"],  # Charge-balanced cathode overpotential
        "V_applied": V_applied,
        "flux_anode": flux_anode,
        "flux_cathode": flux_cathode,
        "j_OER_map": j_OER_map,
        "j_CER_map": j_CER_map,
        "eta_F_map": eta_F_map,
        "light_results": light_results,
    }


# =============================================================================
# J-V Curve Generation
# =============================================================================
def generate_jv_curve(T: float = None, verbose: bool = True) -> dict:
    """
    Compute J-V curve by sweeping V_applied.

    Args:
        T: Temperature [K]. None → OPS.T.
        verbose: Print progress.

    Returns:
        dict with voltages, J, STH arrays.
    """
    T_val = T if T is not None else OPS.T
    voltages = np.linspace(0.8, 2.5, 30)
    light = compute_photocurrent_map(verbose=False)

    J_vals = []
    STH_vals = []
    eta_F_vals = []

    for V in voltages:
        op = compute_operating_point(light, V_applied=V, T=T_val, verbose=False)
        J_vals.append(op["J_op"] / 10.0)  # mA/cm²
        STH_vals.append(op["STH"])
        eta_F_vals.append(op["eta_F"] * 100)

    return {
        "voltages": voltages,
        "J_mA": np.array(J_vals),
        "STH": np.array(STH_vals),
        "eta_F": np.array(eta_F_vals),
    }


# =============================================================================
# Visualization
# =============================================================================
def plot_results(echem_results, verbose=True):
    """Generate Phase 3 plots (2 figures)."""
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    # ---- Plot 1: J-V Curve and STH ----
    if verbose:
        print("  Generating J-V curve...")
    jv = generate_jv_curve(verbose=False)

    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(14, 6))

    ax1a.plot(jv["voltages"], jv["J_mA"], linewidth=2, color="#2E86AB")
    ax1a.set_xlabel("V_applied (V)")
    ax1a.set_ylabel("J_op (mA/cm²)")
    ax1a.set_title("J-V Curve (3D InGaN PEC)")
    ax1a.axvline(x=OER.E0, color="gray", linestyle="--", alpha=0.3, label="E⁰_OER")
    ax1a.legend()
    ax1a.set_ylim(bottom=0)

    ax1b.plot(jv["voltages"], jv["STH"], linewidth=2, color="#C73E1D")
    ax1b.set_xlabel("V_applied (V)")
    ax1b.set_ylabel("STH (%)")
    ax1b.set_title("STH Efficiency vs. Voltage")
    ax1b.set_ylim(bottom=0)

    # Mark peak
    idx_max = np.argmax(jv["STH"])
    ax1b.plot(
        jv["voltages"][idx_max],
        jv["STH"][idx_max],
        "*",
        markersize=15,
        color="gold",
        markeredgecolor="black",
    )
    ax1b.annotate(
        f"Peak: {jv['STH'][idx_max]:.3f}% @ {jv['voltages'][idx_max]:.2f}V",
        xy=(jv["voltages"][idx_max], jv["STH"][idx_max]),
        xytext=(10, -20),
        textcoords="offset points",
        fontsize=10,
    )

    fig1.tight_layout()
    save_figure(fig1, "phase3_jv_curve_3d")

    # ---- Plot 2: Overpotential Loss Breakdown ----
    fig2, ax2 = plt.subplots(figsize=(8, 6))

    losses = {
        "E_thermo\n(1.23 V)": OER.E0 - HER.E0,
        "η_OER": echem_results["eta_anode"],
        "η_HER": abs(echem_results["eta_cathode"]),
    }
    labels = list(losses.keys())
    values = list(losses.values())
    colors = ["#264653", "#2E86AB", "#44BBA4"]

    bars = ax2.bar(labels, values, color=colors, edgecolor="black", width=0.5)
    ax2.set_ylabel("Voltage (V)")
    ax2.set_title(
        f"Voltage Loss Breakdown (V_applied = {echem_results['V_applied']:.2f} V, "
        f"η_F = {echem_results['eta_F']*100:.2f}%)"
    )

    for bar, val in zip(bars, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}V",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig2.tight_layout()
    save_figure(fig2, "phase3_overpotential_3d")

    plt.close("all")
    if verbose:
        print("  ✓ All Phase 3 plots saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    print()

    # Phase 2 first
    light = compute_photocurrent_map(verbose=True)

    # Phase 3
    echem = compute_operating_point(light, V_applied=1.8, verbose=True)
    plot_results(echem, verbose=True)

    # Save data
    save_data(
        "phase3_electrochemistry_3d",
        j_OER=np.array([echem["j_OER"]]),
        j_CER=np.array([echem["j_CER"]]),
        j_HER=np.array([echem["j_HER"]]),
        eta_F=np.array([echem["eta_F"]]),
        STH=np.array([echem["STH"]]),
    )

    print("\n" + "=" * 60)
    print("Phase 3 Complete! 3D electrochemistry computed.")
    print(f"  j_OER:  {echem['j_OER']:.4e} A/m²")
    print(f"  j_CER:  {echem['j_CER']:.4e} A/m²")
    print(f"  η_F:    {echem['eta_F']*100:.2f}%")
    print(f"  STH:    {echem['STH']:.4f}%")
    print("=" * 60)
