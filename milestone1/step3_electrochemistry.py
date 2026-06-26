"""
Step 3: Seawater Electrochemistry for In₀.₂Ga₀.₈N PEC Cell
=============================================================
Milestone 1 · Phase 1 (1D Electrode Model)

Models the electrochemical half-reactions at the InGaN photoanode
and Pt cathode in seawater electrolyte. Seawater introduces the
competing Chlorine Evolution Reaction (CER) alongside the desired
Oxygen Evolution Reaction (OER), which directly impacts the
Faradaic efficiency of hydrogen production.

Physics:
    Butler-Volmer kinetics:
        j = j₀ × [exp(α_a·F·η / RT) − exp(−α_c·F·η / RT)]
    where η = V − E⁰ (overpotential, V vs RHE).

    Three electrode reactions:
        OER (anode):  4OH⁻ → O₂ + 2H₂O + 4e⁻    E⁰ = 1.23 V
        CER (anode):  2Cl⁻ → Cl₂ + 2e⁻            E⁰ = 1.36 V
        HER (cathode): 2H₂O + 2e⁻ → H₂ + 2OH⁻    E⁰ = 0.00 V

    Cell voltage decomposition:
        V_cell = (E⁰_OER − E⁰_HER) + η_anode + |η_cathode| + J·R_ohmic

    Faradaic efficiency for H₂:
        η_F = j_OER / (j_OER + j_CER)
        represents fraction of anodic current producing O₂ (matched to H₂)

Key seawater considerations:
    - CER is kinetically favored (2e⁻ vs 4e⁻ for OER) despite
      higher thermodynamic potential (1.36 vs 1.23 V)
    - [Cl⁻] ≈ 0.546 M >> [OH⁻] ≈ 1.26×10⁻³ M at pH 8.1
    - CER becomes dominant above ~1.5 V on non-selective electrodes
    - InGaN photoelectrode selectivity is poorly characterized

Usage:
    python milestone1/step3_electrochemistry.py

Output:
    - results/plots/step3_butler_volmer.{png,pdf}
    - results/plots/step3_tafel.{png,pdf}
    - results/plots/step3_faradaic_efficiency.{png,pdf}
    - results/plots/step3_cell_voltage.{png,pdf}
    - results/data/step3_results.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.optimize import brentq

from config import CONST, ELEC, OER, HER, CER, GEOM
from utils import setup_plotting, save_figure, save_data, ensure_dirs

# ============================================================
# Butler-Volmer Kinetics
# ============================================================


def butler_volmer(
    eta: np.ndarray | float,
    j0: float,
    alpha_a: float,
    alpha_c: float,
    T: float = 298.15,
) -> np.ndarray | float:
    """
    Butler-Volmer equation for electrode kinetics.

    j = j₀ × [exp(α_a·F·η / RT) − exp(−α_c·F·η / RT)]

    At large |η| (Tafel regime), this simplifies to:
        η = (RT / α·F) × ln(j / j₀)
    giving a Tafel slope of 2.303·RT/(α·F) ≈ 118 mV/dec at 25°C for α=0.5.

    Args:
        eta: Overpotential [V]. Positive = anodic (oxidation).
        j0: Exchange current density [A/m²].
        alpha_a: Anodic transfer coefficient [-].
        alpha_c: Cathodic transfer coefficient [-].
        T: Temperature [K].

    Returns:
        Current density [A/m²]. Positive = anodic.
    """
    f = CONST.F / (CONST.R * T)
    return j0 * (np.exp(alpha_a * f * eta) - np.exp(-alpha_c * f * eta))


def oer_current(
    V_anode: np.ndarray | float,
    T: float = 298.15,
) -> np.ndarray | float:
    """
    OER current density as a function of anode potential.

    OER: 4OH⁻ → O₂ + 2H₂O + 4e⁻
    η_OER = V_anode − E⁰_OER

    Args:
        V_anode: Anode potential [V vs RHE].
        T: Temperature [K].

    Returns:
        OER current density [A/m²].
    """
    eta = V_anode - OER.E0
    return butler_volmer(eta, OER.j0, OER.alpha_a, OER.alpha_c, T)


def cer_current(
    V_anode: np.ndarray | float,
    T: float = 298.15,
) -> np.ndarray | float:
    """
    CER current density as a function of anode potential.

    CER: 2Cl⁻ → Cl₂ + 2e⁻
    η_CER = V_anode − E⁰_CER

    The CER is the primary competing anodic reaction in seawater.
    Despite OER being thermodynamically favored (1.23 vs 1.36 V),
    CER has kinetic advantages: 2-electron pathway vs 4-electron
    for OER, and high [Cl⁻] concentration in seawater.

    Args:
        V_anode: Anode potential [V vs RHE].
        T: Temperature [K].

    Returns:
        CER current density [A/m²].
    """
    eta = V_anode - CER.E0
    return butler_volmer(eta, CER.j0, CER.alpha_a, CER.alpha_c, T)


def her_current(
    V_cathode: np.ndarray | float,
    T: float = 298.15,
) -> np.ndarray | float:
    """
    HER current density as a function of cathode potential.

    HER: 2H₂O + 2e⁻ → H₂ + 2OH⁻
    η_HER = V_cathode − E⁰_HER

    On Pt cathode (Type 2 PEC-E configuration), HER is facile
    with j₀ ≈ 10⁻³ A/cm² — negligible overpotential loss.

    Args:
        V_cathode: Cathode potential [V vs RHE].
        T: Temperature [K].

    Returns:
        HER current density [A/m²]. Negative = cathodic (reduction).
    """
    eta = V_cathode - HER.E0
    return butler_volmer(eta, HER.j0, HER.alpha_a, HER.alpha_c, T)


def faradaic_efficiency_oer(
    j_oer: np.ndarray,
    j_cer: np.ndarray,
) -> np.ndarray:
    """
    OER Faradaic efficiency — fraction of anodic current producing O₂.

    η_F = j_OER / (j_OER + j_CER)

    When η_F = 1, all anodic current goes to OER (ideal).
    When η_F < 1, some current is wasted on CER (Cl₂ production).
    For H₂ production, η_F directly scales the useful H₂ yield
    because each O₂ produced at the anode corresponds to 2 H₂
    at the cathode (stoichiometric matching).

    Args:
        j_oer: OER current density [A/m²].
        j_cer: CER current density [A/m²].

    Returns:
        Faradaic efficiency [-], between 0 and 1.
    """
    j_oer = np.asarray(j_oer, dtype=float)
    j_cer = np.asarray(j_cer, dtype=float)
    j_total = np.abs(j_oer) + np.abs(j_cer)
    result = np.ones_like(j_total, dtype=float)
    mask = j_total > 1e-20
    np.divide(np.abs(j_oer), j_total, out=result, where=mask)
    return result


def find_anode_potential(
    J_target: float,
    T: float = 298.15,
) -> float:
    """
    Find the anode potential that produces a target total anodic current.

    Solves: j_OER(V_a) + j_CER(V_a) = J_target

    Args:
        J_target: Target total anodic current [A/m²].
        T: Temperature [K].

    Returns:
        Anode potential [V vs RHE].
    """
    if J_target <= 0:
        return OER.E0

    def residual(V_a):
        j_a = max(0, oer_current(V_a, T)) + max(0, cer_current(V_a, T))
        return j_a - J_target

    try:
        return brentq(residual, OER.E0, 4.0, xtol=1e-10)
    except ValueError:
        # Fallback: Tafel approximation for OER alone
        f = CONST.F / (CONST.R * T)
        return OER.E0 + np.log(J_target / OER.j0) / (OER.alpha_a * f)


def find_cathode_potential(
    J_target: float,
    T: float = 298.15,
) -> float:
    """
    Find the cathode potential for a target HER current.

    For cathodic reaction, current is negative. We find the potential
    where |j_HER| = J_target.

    Args:
        J_target: Target absolute cathode current [A/m²].
        T: Temperature [K].

    Returns:
        Cathode potential [V vs RHE]. Negative for cathodic operation.
    """
    if J_target <= 0:
        return HER.E0

    f = CONST.F / (CONST.R * T)

    def residual(V_c):
        return -her_current(V_c, T) - J_target

    try:
        return brentq(residual, -3.0, HER.E0, xtol=1e-10)
    except ValueError:
        return HER.E0 - np.log(J_target / HER.j0) / (HER.alpha_c * f)


# ============================================================
# Cell Voltage Decomposition
# ============================================================


def cell_voltage_breakdown(
    J_targets: np.ndarray,
    T: float = 298.15,
) -> dict:
    """
    Compute cell voltage breakdown for an array of target currents.

    V_cell = V_anode − V_cathode + J × R_electrolyte

    where R_electrolyte = L_gap / κ (electrolyte resistance per unit area).

    Args:
        J_targets: Array of target current densities [A/m²].
        T: Temperature [K].

    Returns:
        Dictionary with V_cell, V_anode, V_cathode, V_ohmic,
        eta_anode (overpotential), eta_cathode, eta_F arrays.
    """
    R_elec = GEOM.height / ELEC.conductivity  # Electrolyte resistance [Ω·m²]

    V_anode_arr = np.zeros_like(J_targets)
    V_cathode_arr = np.zeros_like(J_targets)
    eta_F_arr = np.zeros_like(J_targets)

    for i, J in enumerate(J_targets):
        V_anode_arr[i] = find_anode_potential(J, T)
        V_cathode_arr[i] = find_cathode_potential(J, T)

        j_oer_at_Va = max(0, oer_current(V_anode_arr[i], T))
        j_cer_at_Va = max(0, cer_current(V_anode_arr[i], T))
        eta_F_arr[i] = faradaic_efficiency_oer(
            np.array([j_oer_at_Va]), np.array([j_cer_at_Va])
        )[0]

    V_ohmic = J_targets * R_elec
    eta_anode = V_anode_arr - OER.E0
    eta_cathode = np.abs(V_cathode_arr - HER.E0)
    V_thermo = OER.E0 - HER.E0  # 1.23 V

    V_cell = V_thermo + eta_anode + eta_cathode + V_ohmic

    return {
        "J": J_targets,
        "V_cell": V_cell,
        "V_thermo": V_thermo,
        "V_anode": V_anode_arr,
        "V_cathode": V_cathode_arr,
        "V_ohmic": V_ohmic,
        "eta_anode": eta_anode,
        "eta_cathode": eta_cathode,
        "eta_F": eta_F_arr,
    }


# ============================================================
# Main Simulation
# ============================================================


def run_step3(T: float = 298.15, verbose: bool = True) -> dict:
    """
    Run the complete electrochemistry simulation for InGaN/seawater.

    Computes:
        1. Anodic BV curves (OER, CER, total) from 1.0 to 2.5 V
        2. Cathodic BV curve (HER) from −1.0 to 0.5 V
        3. Faradaic efficiency vs. anode potential
        4. Cell voltage decomposition for J = 0.001 to 100 A/m²
        5. Tafel slopes for OER, CER, HER

    Args:
        T: Temperature [K].
        verbose: Print results.

    Returns:
        Dictionary with all electrochemistry results.
    """
    if verbose:
        print("=" * 60)
        print("Step 3: Seawater Electrochemistry (OER + CER + HER)")
        print("=" * 60)
        print("  Material:          In₀.₂Ga₀.₈N photoanode + Pt cathode")
        print(f"  Electrolyte:       Seawater (pH {ELEC.pH}, {ELEC.c_Cl:.0f} mM Cl⁻)")
        print(f"  Temperature:       {T:.1f} K ({T - 273.15:.1f} C)")
        print(f"  j0(OER):           {OER.j0:.1e} A/m2  | E0 = {OER.E0:.2f} V")
        print(f"  j0(CER):           {CER.j0:.1e} A/m2  | E0 = {CER.E0:.2f} V")
        print(f"  j0(HER):           {HER.j0:.1e} A/m2  | E0 = {HER.E0:.2f} V")
        print(f"  [Cl-]:             {ELEC.c_Cl:.0f} mol/m3 ({ELEC.c_Cl / 1000:.3f} M)")
        print(f"  [OH-]:             {ELEC.c_OH:.2e} mol/m3")
        print(f"  Electrolyte gap:   {GEOM.height * 1e3:.1f} mm")
        print(f"  R_electrolyte:     {GEOM.height / ELEC.conductivity:.4f} ohm*m2")

    # ---- Anodic reactions: OER vs CER ----
    V_anode = np.linspace(1.0, 2.5, 500)
    j_oer = oer_current(V_anode, T)
    j_cer = cer_current(V_anode, T)

    # Only positive (anodic) currents are physically meaningful
    j_oer_pos = np.maximum(0, j_oer)
    j_cer_pos = np.maximum(0, j_cer)
    j_anode_total = j_oer_pos + j_cer_pos

    # Faradaic efficiency along anode potential sweep
    eta_F_vs_V = faradaic_efficiency_oer(j_oer_pos, j_cer_pos)

    # ---- Cathodic reaction: HER ----
    V_cathode = np.linspace(-1.0, 0.5, 500)
    j_her = her_current(V_cathode, T)

    # ---- Cell voltage breakdown ----
    J_targets = np.logspace(-1, 2, 100)  # 0.1 to 100 A/m2
    cell = cell_voltage_breakdown(J_targets, T)

    # ---- Tafel slopes (for validation) ----
    # Theoretical: 2.303 × RT/(α×F) = 2.303 × 0.02569 / 0.5 = 0.1183 V/dec
    tafel_RT = 2.303 * CONST.R * T / (OER.alpha_a * CONST.F)

    if verbose:
        print("\n--- Tafel Analysis ---")
        print(f"  Theoretical slope:  {tafel_RT * 1e3:.1f} mV/dec (for alpha=0.5)")

        # Compute numerical Tafel slope from OER data in Tafel regime (η > 0.1 V)
        eta_oer = V_anode - OER.E0
        tafel_mask = (eta_oer > 0.1) & (j_oer_pos > 0)
        if np.any(tafel_mask):
            log_j = np.log10(j_oer_pos[tafel_mask])
            eta_fit = eta_oer[tafel_mask]
            # Linear fit: η = a + b × log10(j) → b is Tafel slope
            coeffs = np.polyfit(log_j, eta_fit, 1)
            numerical_tafel = coeffs[0] * 1e3  # V → mV
            print(f"  Numerical (OER):    {numerical_tafel:.1f} mV/dec")
            tafel_ok = abs(numerical_tafel - tafel_RT * 1e3) < 10  # within 10 mV
            print(f"  Match:              {'PASS' if tafel_ok else 'CHECK'}")
        else:
            numerical_tafel = tafel_RT * 1e3

        print("\n--- Key Benchmarks ---")
        for J_target in [1, 10, 50]:
            idx = np.argmin(np.abs(J_targets - J_target))
            V_c = cell["V_cell"][idx]
            eta_f = cell["eta_F"][idx]
            print(
                f"  J={J_target:3.0f} A/m2 ({J_target / 10:.1f} mA/cm2): "
                f"V_cell={V_c:.2f} V, eta_F={eta_f:.1%}"
            )

        # Check onset potentials
        print("\n--- Onset Potentials ---")
        # OER onset: where j_OER > 0.1 A/m2
        oer_onset_mask = j_oer_pos > 0.1
        if np.any(oer_onset_mask):
            print(f"  OER onset (0.1 A/m2): {V_anode[oer_onset_mask][0]:.2f} V vs RHE")
        cer_onset_mask = j_cer_pos > 0.1
        if np.any(cer_onset_mask):
            print(f"  CER onset (0.1 A/m2): {V_anode[cer_onset_mask][0]:.2f} V vs RHE")

    return {
        "V_anode": V_anode,
        "j_OER": j_oer_pos,
        "j_CER": j_cer_pos,
        "j_anode_total": j_anode_total,
        "eta_F_vs_V": eta_F_vs_V,
        "V_cathode": V_cathode,
        "j_HER": j_her,
        "cell": cell,
        "tafel_slope_mV": tafel_RT * 1e3,
    }


# ============================================================
# Visualization — 4 Publication-Quality Plots
# ============================================================


def plot_results(results: dict) -> None:
    """
    Generate all Step 3 plots.

    Plots:
        1. Butler-Volmer curves (OER, CER, total anodic + HER)
        2. Tafel plots (log|j| vs η)
        3. Faradaic efficiency vs. anode potential
        4. Cell voltage decomposition vs. current density

    Args:
        results: Output dictionary from run_step3().
    """
    plt = setup_plotting()
    ensure_dirs()

    V_a = results["V_anode"]
    j_oer_mA = results["j_OER"] / 10  # A/m2 → mA/cm2
    j_cer_mA = results["j_CER"] / 10
    j_tot_mA = results["j_anode_total"] / 10

    # ---- Plot 1: Butler-Volmer Curves ----
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(14, 6))

    # Anodic (left)
    ax1a.plot(V_a, j_oer_mA, linewidth=2, color="#C73E1D", label="OER (H2O -> O2)")
    ax1a.plot(V_a, j_cer_mA, linewidth=2, color="#44BBA4", label="CER (Cl- -> Cl2)")
    ax1a.plot(V_a, j_tot_mA, "--", linewidth=1.5, color="black", label="Total anodic")
    ax1a.set_xlabel("Anode Potential (V vs RHE)")
    ax1a.set_ylabel("Current Density (mA/cm2)")
    ax1a.set_title("Anodic Reactions in Seawater")
    ax1a.set_xlim(1.0, 2.5)
    ax1a.set_ylim(0, min(max(j_tot_mA) * 1.1, 500))
    ax1a.legend()

    # Cathodic (right)
    V_c = results["V_cathode"]
    j_her_mA = results["j_HER"] / 10
    ax1b.plot(V_c, j_her_mA, linewidth=2, color="#2E86AB", label="HER (H2O -> H2)")
    ax1b.set_xlabel("Cathode Potential (V vs RHE)")
    ax1b.set_ylabel("Current Density (mA/cm2)")
    ax1b.set_title("Cathodic Reaction (Pt)")
    ax1b.set_xlim(-1.0, 0.5)
    ax1b.legend()

    fig1.suptitle(
        "Butler-Volmer Kinetics: InGaN/Seawater PEC Cell", fontsize=14, y=1.02
    )
    fig1.tight_layout()
    save_figure(fig1, "step3_butler_volmer")

    # ---- Plot 2: Tafel Plots ----
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    # OER Tafel
    eta_oer = V_a - OER.E0
    mask_oer = (results["j_OER"] > 0.01) & (eta_oer > 0.05)
    if np.any(mask_oer):
        ax2.plot(
            eta_oer[mask_oer],
            np.log10(results["j_OER"][mask_oer] / 10),
            linewidth=2,
            color="#C73E1D",
            label="OER",
        )

    # CER Tafel
    eta_cer = V_a - CER.E0
    mask_cer = (results["j_CER"] > 0.01) & (eta_cer > 0.05)
    if np.any(mask_cer):
        ax2.plot(
            eta_cer[mask_cer],
            np.log10(results["j_CER"][mask_cer] / 10),
            linewidth=2,
            color="#44BBA4",
            label="CER",
        )

    # HER Tafel (use |eta| and |j|)
    eta_her = np.abs(V_c - HER.E0)
    j_her_abs = np.abs(results["j_HER"])
    mask_her = (j_her_abs > 0.01) & (eta_her > 0.05)
    if np.any(mask_her):
        ax2.plot(
            eta_her[mask_her],
            np.log10(j_her_abs[mask_her] / 10),
            linewidth=2,
            color="#2E86AB",
            label="HER (Pt)",
        )

    # Theoretical Tafel slope line
    tafel_slope = results["tafel_slope_mV"]
    ax2.annotate(
        f"Tafel slope = {tafel_slope:.0f} mV/dec",
        xy=(0.5, 0.9),
        xycoords="axes fraction",
        fontsize=11,
        color="gray",
    )

    ax2.set_xlabel("|Overpotential| (V)")
    ax2.set_ylabel("log10 |j| (mA/cm2)")
    ax2.set_title("Tafel Analysis")
    ax2.legend()
    ax2.set_xlim(0, 1.0)
    save_figure(fig2, "step3_tafel")

    # ---- Plot 3: Faradaic Efficiency ----
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.plot(V_a, results["eta_F_vs_V"] * 100, linewidth=2, color="#2E86AB")
    ax3.axhline(y=100, color="gray", linestyle=":", alpha=0.5)
    ax3.axvline(
        x=OER.E0,
        color="#C73E1D",
        linestyle="--",
        alpha=0.5,
        label=f"E0(OER) = {OER.E0:.2f} V",
    )
    ax3.axvline(
        x=CER.E0,
        color="#44BBA4",
        linestyle="--",
        alpha=0.5,
        label=f"E0(CER) = {CER.E0:.2f} V",
    )
    ax3.set_xlabel("Anode Potential (V vs RHE)")
    ax3.set_ylabel("OER Faradaic Efficiency (%)")
    ax3.set_title("H2 Production Selectivity vs. Cl2 Parasitic Reaction")
    ax3.set_xlim(1.0, 2.5)
    ax3.set_ylim(0, 105)
    ax3.legend()
    save_figure(fig3, "step3_faradaic_efficiency")

    # ---- Plot 4: Cell Voltage Decomposition ----
    cell = results["cell"]
    J_mA = cell["J"] / 10  # A/m2 → mA/cm2

    fig4, ax4 = plt.subplots(figsize=(10, 7))
    ax4.fill_between(
        J_mA,
        0,
        cell["V_thermo"],
        alpha=0.3,
        color="#264653",
        label="Thermodynamic (1.23 V)",
    )
    ax4.fill_between(
        J_mA,
        cell["V_thermo"],
        cell["V_thermo"] + cell["eta_anode"],
        alpha=0.3,
        color="#C73E1D",
        label="Anode overpotential",
    )
    ax4.fill_between(
        J_mA,
        cell["V_thermo"] + cell["eta_anode"],
        cell["V_thermo"] + cell["eta_anode"] + cell["eta_cathode"],
        alpha=0.3,
        color="#2E86AB",
        label="Cathode overpotential",
    )
    ax4.fill_between(
        J_mA,
        cell["V_thermo"] + cell["eta_anode"] + cell["eta_cathode"],
        cell["V_cell"],
        alpha=0.3,
        color="#E9C46A",
        label="Ohmic (electrolyte)",
    )
    ax4.plot(J_mA, cell["V_cell"], "k-", linewidth=2, label="Total V_cell")
    ax4.set_xlabel("Current Density (mA/cm2)")
    ax4.set_ylabel("Cell Voltage (V)")
    ax4.set_title("PEC Cell Voltage Decomposition")
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, max(cell["V_cell"][cell["J"] <= 100]) * 1.1)
    ax4.legend(loc="upper left")
    save_figure(fig4, "step3_cell_voltage")

    plt.close("all")
    print("\n  All 4 Step 3 plots saved to results/plots/")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    print()

    results = run_step3(verbose=True)

    # Save data
    save_data(
        "step3_results",
        V_anode=results["V_anode"],
        j_OER=results["j_OER"],
        j_CER=results["j_CER"],
        j_anode_total=results["j_anode_total"],
        eta_F_vs_V=results["eta_F_vs_V"],
        V_cathode=results["V_cathode"],
        j_HER=results["j_HER"],
        J_cell=results["cell"]["J"],
        V_cell=results["cell"]["V_cell"],
        eta_F_cell=results["cell"]["eta_F"],
    )

    # Generate plots
    plot_results(results)

    print("\n" + "=" * 60)
    print("Step 3 Complete!")
    print(
        f"  Tafel slope:       {results['tafel_slope_mV']:.0f} mV/dec (expected ~118)"
    )
    print("  Plots:             4 saved to results/plots/")
    print("  Data:              results/data/step3_results.npz")
    print("=" * 60)
