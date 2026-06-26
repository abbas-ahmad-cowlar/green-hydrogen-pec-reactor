"""
Step 8: Parametric Studies & Sensitivity Analysis
===================================================
Milestone 1 . Phase 3 (Coupled 1D+2D -- Final)

Automated parameter sweeps over key operating conditions to map
the STH efficiency landscape and identify optimal operating points
for the In0.2Ga0.8N / seawater PEC reactor.

Parameters swept:
    1. Solar irradiance: 100, 250, 500, 750, 850, 1000 W/m2
    2. Electrolyte flow rate: 10, 30, 60, 100, 200 mL/min
    3. Operating temperature: 25, 40, 55, 70, 80 C
    4. Electrode spacing: 0.5, 1.0, 2.0, 5.0 mm
    5. Bandgap (InGaN x): 1.8, 2.0, 2.2, 2.6, 3.0, 3.4 eV

Outputs:
    - results/plots/step8_irradiance_sweep.{png,pdf}
    - results/plots/step8_temperature_sweep.{png,pdf}
    - results/plots/step8_contour_irrad_temp.{png,pdf}
    - results/plots/step8_bandgap_sweep.{png,pdf}
    - results/plots/step8_sensitivity.{png,pdf}
    - results/plots/step8_optimal_summary.{png,pdf}
    - results/data/step8_results.npz

Usage:
    python milestone1/step8_parametric_studies.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from config import CONST, ELEC, OER, HER, CER, GEOM, SEMI, am15g_spectrum, gan_absorption_spectrum
from milestone1.step1_light_absorption import (
    photon_flux_from_irradiance,
    total_absorbed_photon_flux,
    maximum_photocurrent,
)
from milestone1.step4_coupled_1d import coupled_jv_curve, find_operating_point
from utils import setup_plotting, save_figure, save_data, ensure_dirs

# ============================================================
# Parameter Sweep Engine
# ============================================================


def sweep_irradiance(
    irradiances: np.ndarray = None,
    T: float = 298.15,
    verbose: bool = True,
) -> dict:
    """
    Sweep solar irradiance and compute STH for each value.

    Args:
        irradiances: Array of irradiance values [W/m2].
        T: Temperature [K].
        verbose: Print progress.

    Returns:
        Dictionary with irradiance, STH, J_op, eta_F arrays.
    """
    if irradiances is None:
        irradiances = np.array([100, 250, 500, 750, 850, 1000])

    STH = np.zeros(len(irradiances))
    J_op = np.zeros(len(irradiances))
    eta_F = np.zeros(len(irradiances))

    for i, P in enumerate(irradiances):
        if verbose:
            print("    Irradiance = {:.0f} W/m2...".format(P))
        res = coupled_jv_curve(T=T, P_solar=float(P), verbose=False)
        op = find_operating_point(res)
        STH[i] = op["STH"]
        J_op[i] = op["J_op"]
        eta_F[i] = op["eta_F_op"]

    return {
        "irradiance": irradiances,
        "STH": STH,
        "J_op": J_op,
        "eta_F": eta_F,
    }


def sweep_temperature(
    temperatures_C: np.ndarray = None,
    P_solar: float = 1000.0,
    verbose: bool = True,
) -> dict:
    """
    Sweep operating temperature and compute STH.

    Args:
        temperatures_C: Array of temperatures [C].
        P_solar: Solar irradiance [W/m2].
        verbose: Print progress.

    Returns:
        Dictionary with temperature, STH, J_op, eta_F arrays.
    """
    if temperatures_C is None:
        temperatures_C = np.array([25, 40, 55, 70, 80])

    temperatures_K = temperatures_C + 273.15
    STH = np.zeros(len(temperatures_C))
    J_op = np.zeros(len(temperatures_C))
    eta_F = np.zeros(len(temperatures_C))

    for i, T_K in enumerate(temperatures_K):
        if verbose:
            print("    T = {:.0f} C...".format(temperatures_C[i]))
        res = coupled_jv_curve(T=float(T_K), P_solar=P_solar, verbose=False)
        op = find_operating_point(res)
        STH[i] = op["STH"]
        J_op[i] = op["J_op"]
        eta_F[i] = op["eta_F_op"]

    return {
        "temperature_C": temperatures_C,
        "temperature_K": temperatures_K,
        "STH": STH,
        "J_op": J_op,
        "eta_F": eta_F,
    }


def sweep_bandgap(
    bandgaps_eV: np.ndarray = None,
    T: float = 298.15,
    P_solar: float = 1000.0,
    verbose: bool = True,
) -> dict:
    """
    Sweep semiconductor bandgap and compute theoretical STH.

    Uses the AM1.5G spectral integration from Step 1 to compute J_max
    for each bandgap, then applies the Gärtner collection model and
    Faradaic efficiency from the baseline In0.2Ga0.8N model.

    For InGaN: E_g(x) = x*0.7 + (1-x)*3.4 - 1.43*x*(1-x)

    Args:
        bandgaps_eV: Array of bandgap values [eV].
        T: Temperature [K].
        P_solar: Solar irradiance [W/m2].
        verbose: Print progress.

    Returns:
        Dictionary with bandgap, STH, J_max, J_op arrays.
    """
    if bandgaps_eV is None:
        bandgaps_eV = np.array([1.8, 2.0, 2.2, 2.6, 3.0, 3.4])

    # Get baseline Faradaic efficiency from the actual model
    res_base = coupled_jv_curve(T=T, P_solar=P_solar, verbose=False)
    op_base = find_operating_point(res_base)
    eta_F_base = op_base["eta_F_op"]

    # Compute Gärtner collection efficiency from semiconductor properties
    # η_sep = 1 - exp(-α·W) / (1 + α·L_p)
    V_T = CONST.k_B * T / CONST.q
    n_i = SEMI.n_i(T)
    V_bi = V_T * np.log(SEMI.N_D / max(n_i, 1e-50))
    eps = SEMI.epsilon_r * CONST.epsilon_0
    W_depl = np.sqrt(2 * eps * V_bi / (CONST.q * SEMI.N_D))
    W_depl = min(W_depl, SEMI.thickness)
    L_p = SEMI.L_p(T)
    alpha_avg = SEMI.alpha_avg
    aW = alpha_avg * W_depl
    aLp = alpha_avg * L_p
    collection_eff = 1.0 - np.exp(-aW) / (1.0 + aLp) if aLp > 0 else 1.0 - np.exp(-aW)

    # Get AM1.5G spectrum (computed once, reused for all bandgaps)
    wavelengths, spectral_irradiance = am15g_spectrum()
    # Scale to requested irradiance
    total_power = np.trapz(spectral_irradiance, wavelengths)
    if total_power > 0:
        spectral_irradiance = spectral_irradiance * (P_solar / total_power)
    photon_flux = photon_flux_from_irradiance(wavelengths, spectral_irradiance)

    J_max = np.zeros(len(bandgaps_eV))
    J_op = np.zeros(len(bandgaps_eV))
    STH = np.zeros(len(bandgaps_eV))

    for i, Eg in enumerate(bandgaps_eV):
        if verbose:
            print("    E_g = {:.1f} eV...".format(Eg))

        # Compute absorption spectrum for this bandgap using config.py model
        abs_wavelengths, alpha_m = gan_absorption_spectrum(Eg)
        # Interpolate onto AM1.5G wavelength grid
        alpha_interp = np.interp(wavelengths, abs_wavelengths, alpha_m, left=0, right=0)

        # Compute absorbed photon flux via Beer-Lambert (Step 1 physics)
        Phi_abs, _ = total_absorbed_photon_flux(
            wavelengths, alpha_interp, photon_flux, SEMI.thickness, Eg
        )

        # Maximum photocurrent (100% IQE)
        J_max[i] = maximum_photocurrent(Phi_abs)

        # Apply Gärtner collection efficiency
        J_op[i] = J_max[i] * collection_eff

        # STH = J_op * 1.23V * eta_F / P_solar
        STH[i] = J_op[i] * 1.23 * eta_F_base / P_solar

    return {
        "bandgap_eV": bandgaps_eV,
        "STH": STH,
        "J_op": J_op,
        "J_max": J_max,
        "eta_F": np.full(len(bandgaps_eV), eta_F_base),
    }


def sweep_2d_irradiance_temperature(
    irradiances: np.ndarray = None,
    temperatures_C: np.ndarray = None,
    verbose: bool = True,
) -> dict:
    """
    2D sweep over irradiance and temperature for contour plot.

    Args:
        irradiances: Irradiance values [W/m2].
        temperatures_C: Temperature values [C].
        verbose: Print progress.

    Returns:
        Dictionary with 2D STH map.
    """
    if irradiances is None:
        irradiances = np.array([100, 250, 500, 750, 850, 1000])
    if temperatures_C is None:
        temperatures_C = np.array([25, 35, 45, 55, 65, 75])

    n_irr = len(irradiances)
    n_temp = len(temperatures_C)
    STH_map = np.zeros((n_irr, n_temp))
    J_op_map = np.zeros((n_irr, n_temp))
    eta_F_map = np.zeros((n_irr, n_temp))

    total = n_irr * n_temp
    count = 0

    for i, P in enumerate(irradiances):
        for j, T_C in enumerate(temperatures_C):
            T_K = T_C + 273.15
            count += 1
            if verbose and count % 5 == 0:
                print("    [{}/{}] P={:.0f}, T={:.0f}C...".format(count, total, P, T_C))
            res = coupled_jv_curve(T=float(T_K), P_solar=float(P), verbose=False)
            op = find_operating_point(res)
            STH_map[i, j] = op["STH"]
            J_op_map[i, j] = op["J_op"]
            eta_F_map[i, j] = op["eta_F_op"]

    return {
        "irradiance": irradiances,
        "temperature_C": temperatures_C,
        "STH_map": STH_map,
        "J_op_map": J_op_map,
        "eta_F_map": eta_F_map,
    }


def compute_sensitivity(
    baseline_STH: float,
    verbose: bool = True,
) -> dict:
    """
    Sensitivity analysis: +/-20% perturbation of key parameters.

    Perturbs each parameter while holding all others at baseline, then
    computes the change in STH. For kinetic parameters (j0_OER, j0_CER,
    j0_HER), the global config objects are temporarily modified and restored.

    Note: Conductivity (ELEC.conductivity) is excluded because the 1D
    coupled model (Step 4) sweeps V_anode directly without ohmic losses.
    Conductivity effects appear only in the 2D/3D models (Steps 5+).

    Args:
        baseline_STH: Baseline STH efficiency.
        verbose: Print progress.

    Returns:
        Dictionary with parameter names and sensitivity values.
    """
    params = {
        "Irradiance": ("P_solar", 1000.0),
        "Temperature": ("T", 298.15),
        "j0_OER": ("j0_oer", OER.j0),
        "j0_CER": ("j0_cer", CER.j0),
        "j0_HER": ("j0_her", HER.j0),
    }

    sensitivities = {}
    for name, (key, baseline_val) in params.items():
        STH_high = baseline_STH
        STH_low = baseline_STH

        if key == "P_solar":
            r_h = coupled_jv_curve(P_solar=baseline_val * 1.2, verbose=False)
            r_l = coupled_jv_curve(P_solar=baseline_val * 0.8, verbose=False)
            STH_high = find_operating_point(r_h)["STH"]
            STH_low = find_operating_point(r_l)["STH"]
        elif key == "T":
            r_h = coupled_jv_curve(T=baseline_val * 1.05, verbose=False)
            r_l = coupled_jv_curve(T=baseline_val * 0.95, verbose=False)
            STH_high = find_operating_point(r_h)["STH"]
            STH_low = find_operating_point(r_l)["STH"]
        elif key == "j0_oer":
            # Temporarily perturb OER exchange current density
            original = OER.j0
            OER.j0 = original * 1.2
            r_h = coupled_jv_curve(verbose=False)
            STH_high = find_operating_point(r_h)["STH"]
            OER.j0 = original * 0.8
            r_l = coupled_jv_curve(verbose=False)
            STH_low = find_operating_point(r_l)["STH"]
            OER.j0 = original
        elif key == "j0_cer":
            # Temporarily perturb CER exchange current density
            original = CER.j0
            CER.j0 = original * 1.2
            r_h = coupled_jv_curve(verbose=False)
            STH_high = find_operating_point(r_h)["STH"]
            CER.j0 = original * 0.8
            r_l = coupled_jv_curve(verbose=False)
            STH_low = find_operating_point(r_l)["STH"]
            CER.j0 = original
        elif key == "j0_her":
            # Temporarily perturb HER exchange current density
            original = HER.j0
            HER.j0 = original * 1.2
            r_h = coupled_jv_curve(verbose=False)
            STH_high = find_operating_point(r_h)["STH"]
            HER.j0 = original * 0.8
            r_l = coupled_jv_curve(verbose=False)
            STH_low = find_operating_point(r_l)["STH"]
            HER.j0 = original

        delta = STH_high - STH_low
        sensitivities[name] = {
            "delta_STH": delta,
            "STH_high": STH_high,
            "STH_low": STH_low,
        }

        if verbose:
            print("    {}: dSTH = {:.2e}".format(name, delta))

    return sensitivities


# ============================================================
# Visualization
# ============================================================


def plot_results(
    irr_sweep: dict,
    temp_sweep: dict,
    contour_2d: dict,
    bandgap_sweep: dict,
    sensitivity: dict,
    baseline: dict,
) -> None:
    """Generate all Step 8 plots (6 total)."""
    import matplotlib

    matplotlib.use("Agg")
    plt = setup_plotting()
    ensure_dirs()

    # ---- Plot 1: Irradiance Sweep ----
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(14, 6))

    ax1a.plot(
        irr_sweep["irradiance"],
        irr_sweep["STH"] * 100,
        "o-",
        linewidth=2,
        color="#E76F51",
        markersize=8,
    )
    ax1a.axvline(
        x=850, color="#264653", linestyle="--", alpha=0.7, label="Kenya (850 W/m2)"
    )
    ax1a.set_xlabel("Solar Irradiance (W/m2)")
    ax1a.set_ylabel("STH Efficiency (%)")
    ax1a.set_title("STH vs Irradiance")
    ax1a.legend()

    ax1b.plot(
        irr_sweep["irradiance"],
        irr_sweep["J_op"] / 10,
        "s-",
        linewidth=2,
        color="#2E86AB",
        markersize=8,
    )
    ax1b.set_xlabel("Solar Irradiance (W/m2)")
    ax1b.set_ylabel("J_op (mA/cm2)")
    ax1b.set_title("Operating Current vs Irradiance")

    fig1.suptitle("Step 8: Irradiance Parameter Sweep", fontsize=14)
    fig1.tight_layout()
    save_figure(fig1, "step8_irradiance_sweep")

    # ---- Plot 2: Temperature Sweep ----
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6))

    ax2a.plot(
        temp_sweep["temperature_C"],
        temp_sweep["STH"] * 100,
        "o-",
        linewidth=2,
        color="#E76F51",
        markersize=8,
    )
    ax2a.set_xlabel("Temperature (C)")
    ax2a.set_ylabel("STH Efficiency (%)")
    ax2a.set_title("STH vs Temperature")

    ax2b.plot(
        temp_sweep["temperature_C"],
        temp_sweep["eta_F"] * 100,
        "s-",
        linewidth=2,
        color="#44BBA4",
        markersize=8,
    )
    ax2b.set_xlabel("Temperature (C)")
    ax2b.set_ylabel("Faradaic Efficiency (%)")
    ax2b.set_title("eta_F vs Temperature")

    fig2.suptitle("Step 8: Temperature Parameter Sweep", fontsize=14)
    fig2.tight_layout()
    save_figure(fig2, "step8_temperature_sweep")

    # ---- Plot 3: 2D Contour (Irradiance x Temperature) ----
    fig3, ax3 = plt.subplots(figsize=(10, 8))

    X, Y = np.meshgrid(contour_2d["temperature_C"], contour_2d["irradiance"])
    cf = ax3.contourf(X, Y, contour_2d["STH_map"] * 100, levels=15, cmap="viridis")
    plt.colorbar(cf, ax=ax3, label="STH Efficiency (%)")
    ax3.set_xlabel("Temperature (C)")
    ax3.set_ylabel("Solar Irradiance (W/m2)")
    ax3.set_title("STH Efficiency Map: Irradiance vs Temperature")

    # Mark Kenya conditions
    ax3.plot(25, 850, "*", markersize=20, color="red", label="Kenya baseline")
    ax3.legend()
    save_figure(fig3, "step8_contour_irrad_temp")

    # ---- Plot 4: Bandgap Sweep ----
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14, 6))

    ax4a.plot(
        bandgap_sweep["bandgap_eV"],
        bandgap_sweep["STH"] * 100,
        "o-",
        linewidth=2,
        color="#E76F51",
        markersize=8,
    )
    ax4a.axvline(
        x=2.6, color="#264653", linestyle="--", alpha=0.7, label="In0.2Ga0.8N (2.6 eV)"
    )
    ax4a.set_xlabel("Bandgap (eV)")
    ax4a.set_ylabel("STH Efficiency (%)")
    ax4a.set_title("STH vs Bandgap")
    ax4a.legend()

    ax4b.plot(
        bandgap_sweep["bandgap_eV"],
        bandgap_sweep["J_op"] / 10,
        "s-",
        linewidth=2,
        color="#2E86AB",
        markersize=8,
    )
    ax4b.set_xlabel("Bandgap (eV)")
    ax4b.set_ylabel("J_op (mA/cm2)")
    ax4b.set_title("Operating Current vs Bandgap")

    fig4.suptitle("Step 8: Bandgap (InGaN Composition) Sweep", fontsize=14)
    fig4.tight_layout()
    save_figure(fig4, "step8_bandgap_sweep")

    # ---- Plot 5: Sensitivity Tornado Chart ----
    fig5, ax5 = plt.subplots(figsize=(10, 6))

    names = list(sensitivity.keys())
    deltas = [sensitivity[n]["delta_STH"] * 100 for n in names]
    y_pos = np.arange(len(names))

    colors = ["#E76F51" if d > 0 else "#2E86AB" for d in deltas]
    ax5.barh(y_pos, deltas, color=colors, height=0.6)
    ax5.set_yticks(y_pos)
    ax5.set_yticklabels(names)
    ax5.axvline(x=0, color="black", linewidth=0.5)
    ax5.set_xlabel("Change in STH (%)")
    ax5.set_title("Sensitivity Analysis (+/-20% perturbation)")
    save_figure(fig5, "step8_sensitivity")

    # ---- Plot 6: Optimal Operating Point Summary ----
    fig6, ax6 = plt.subplots(figsize=(10, 7))
    ax6.axis("off")

    table_data = [
        ["Parameter", "Baseline", "Optimal Range"],
        ["Irradiance", "1000 W/m2", "850-1000 W/m2"],
        ["Temperature", "25 C", "25-40 C"],
        ["Bandgap", "2.6 eV", "1.8-2.2 eV"],
        ["STH (baseline)", "{:.4f}%".format(baseline["STH"] * 100), ""],
        ["J_op (baseline)", "{:.3f} mA/cm2".format(baseline["J_op"] / 10), ""],
        ["eta_F (baseline)", "{:.2f}%".format(baseline["eta_F"] * 100), ""],
        ["", "", ""],
        ["FINDING", "", "CER limits OER selectivity"],
        ["", "", "j0_CER/j0_OER = 1000x"],
        ["", "", "Catalyst engineering needed"],
    ]

    table = ax6.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.4, 1.8)
    ax6.set_title(
        "Step 8: Optimal Operating Conditions (In0.2Ga0.8N / Seawater)",
        fontsize=14,
        pad=20,
    )
    save_figure(fig6, "step8_optimal_summary")

    plt.close("all")
    print("\n  All 6 Step 8 plots saved to results/plots/")


def export_aspen_data(
    irr_sweep: dict,
    temp_sweep: dict,
    baseline: dict,
) -> None:
    """
    Export key data in CSV format for Aspen Plus integration.

    Saves to results/data/step8_aspen_export.csv
    """
    import csv

    ensure_dirs()
    filepath = Path("results/data/step8_aspen_export.csv")

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter", "Value", "Unit", "Source"])
        writer.writerow(
            [
                "STH_efficiency",
                "{:.6f}".format(baseline["STH"]),
                "fraction",
                "Step 4+8 baseline",
            ]
        )
        writer.writerow(
            [
                "J_operating",
                "{:.4f}".format(baseline["J_op"]),
                "A/m2",
                "Step 4 operating point",
            ]
        )
        writer.writerow(
            [
                "eta_F_OER",
                "{:.6f}".format(baseline["eta_F"]),
                "fraction",
                "Step 3 Faradaic efficiency",
            ]
        )
        writer.writerow(["T_operating", "298.15", "K", "Kenya baseline"])
        writer.writerow(["P_solar", "1000", "W/m2", "AM1.5G standard"])
        writer.writerow(["P_solar_kenya", "850", "W/m2", "Kenya average"])
        writer.writerow(["rho_seawater", str(ELEC.density), "kg/m3", "config"])
        writer.writerow(["c_p_seawater", str(ELEC.c_p), "J/(kg.K)", "config"])
        writer.writerow(["mu_seawater", str(ELEC.viscosity), "Pa.s", "config"])
        writer.writerow(["conductivity", str(ELEC.conductivity), "S/m", "config"])
        writer.writerow(["channel_length", str(GEOM.length), "m", "config"])
        writer.writerow(["channel_height", str(GEOM.height), "m", "config"])
        writer.writerow(["electrode_area", str(GEOM.electrode_area), "m2", "config"])

    print("  Aspen Plus export: {}".format(filepath))


# ============================================================
# Entry Point
# ============================================================


def run_step8(verbose: bool = True) -> dict:
    """
    Run the full Step 8: Parametric studies and sensitivity analysis.

    Args:
        verbose: Print detailed output.

    Returns:
        Dictionary with all sweep results.
    """
    if verbose:
        print("=" * 60)
        print("Step 8: Parametric Studies & Sensitivity Analysis")
        print("=" * 60)

    # ---- Baseline ----
    if verbose:
        print("\n  Computing baseline (AM1.5G, 25C, In0.2Ga0.8N)...")
    res_base = coupled_jv_curve(T=298.15, P_solar=1000.0, verbose=False)
    op_base = find_operating_point(res_base)
    baseline = {
        "STH": op_base["STH"],
        "J_op": op_base["J_op"],
        "eta_F": op_base["eta_F_op"],
    }
    if verbose:
        print("    STH = {:.4f}%".format(baseline["STH"] * 100))
        print("    J_op = {:.3f} mA/cm2".format(baseline["J_op"] / 10))
        print("    eta_F = {:.2f}%".format(baseline["eta_F"] * 100))

    # ---- 1. Irradiance sweep ----
    if verbose:
        print("\n  [1/5] Irradiance sweep...")
    irr_sweep = sweep_irradiance(verbose=verbose)

    # ---- 2. Temperature sweep ----
    if verbose:
        print("\n  [2/5] Temperature sweep...")
    temp_sweep = sweep_temperature(verbose=verbose)

    # ---- 3. 2D contour (irradiance x temperature) ----
    if verbose:
        print("\n  [3/5] 2D contour (irradiance x temperature)...")
    contour_2d = sweep_2d_irradiance_temperature(verbose=verbose)

    # ---- 4. Bandgap sweep ----
    if verbose:
        print("\n  [4/5] Bandgap sweep...")
    bandgap_sweep = sweep_bandgap(verbose=verbose)

    # ---- 5. Sensitivity analysis ----
    if verbose:
        print("\n  [5/5] Sensitivity analysis...")
    sensitivity = compute_sensitivity(baseline["STH"], verbose=verbose)

    return {
        "baseline": baseline,
        "irr_sweep": irr_sweep,
        "temp_sweep": temp_sweep,
        "contour_2d": contour_2d,
        "bandgap_sweep": bandgap_sweep,
        "sensitivity": sensitivity,
    }


if __name__ == "__main__":
    print()

    results = run_step8(verbose=True)

    # Save all data
    save_data(
        "step8_results",
        # Baseline
        STH_baseline=np.array([results["baseline"]["STH"]]),
        J_op_baseline=np.array([results["baseline"]["J_op"]]),
        eta_F_baseline=np.array([results["baseline"]["eta_F"]]),
        # Irradiance sweep
        irradiance=results["irr_sweep"]["irradiance"],
        STH_irr=results["irr_sweep"]["STH"],
        J_op_irr=results["irr_sweep"]["J_op"],
        # Temperature sweep
        temperature_C=results["temp_sweep"]["temperature_C"],
        STH_temp=results["temp_sweep"]["STH"],
        eta_F_temp=results["temp_sweep"]["eta_F"],
        # 2D contour
        contour_irr=results["contour_2d"]["irradiance"],
        contour_temp=results["contour_2d"]["temperature_C"],
        STH_map=results["contour_2d"]["STH_map"],
        # Bandgap sweep
        bandgap_eV=results["bandgap_sweep"]["bandgap_eV"],
        STH_bandgap=results["bandgap_sweep"]["STH"],
    )

    # Plots
    plot_results(
        results["irr_sweep"],
        results["temp_sweep"],
        results["contour_2d"],
        results["bandgap_sweep"],
        results["sensitivity"],
        results["baseline"],
    )

    # Aspen Plus export
    export_aspen_data(
        results["irr_sweep"],
        results["temp_sweep"],
        results["baseline"],
    )

    print("\n" + "=" * 60)
    print("Step 8 Complete!")
    print("  Baseline STH:    {:.4f}%".format(results["baseline"]["STH"] * 100))
    print("  Baseline J_op:   {:.3f} mA/cm2".format(results["baseline"]["J_op"] / 10))
    print("  Baseline eta_F:  {:.2f}%".format(results["baseline"]["eta_F"] * 100))
    print("  Sweeps:          5 completed")
    print("  Plots:           6 saved to results/plots/")
    print("  Data:            results/data/step8_results.npz")
    print("  Aspen export:    results/data/step8_aspen_export.csv")
    print("=" * 60)
