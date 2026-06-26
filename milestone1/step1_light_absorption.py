"""
Step 1: Light Absorption in In₀.₂Ga₀.₈N Photoelectrode
=========================================================
Milestone 1 · Phase 1 (1D Electrode Model)

Physics:
    Beer-Lambert law for wavelength-dependent photon absorption in a
    direct-bandgap InₓGa₁₋ₓN photoelectrode illuminated by AM1.5G sunlight.

    I(x, λ) = I₀(λ) · exp(−α(λ) · x)
    G(x, λ) = α(λ) · Φ₀(λ) · exp(−α(λ) · x)
    G_total(x) = ∫ G(x, λ) dλ   (over 280–λ_cutoff nm)
    J_max = q · ∫₀ᴸ G_total(x) dx

Where:
    I(x,λ) = spectral irradiance at depth x [W/(m²·nm)]
    α(λ)   = wavelength-dependent absorption coefficient [m⁻¹]
    Φ₀(λ)  = incident photon flux [photons/(m²·s·nm)]
    G(x)   = volumetric carrier generation rate [m⁻³·s⁻¹]
    J_max  = maximum photocurrent density (100% IQE assumed) [A/m²]
    L      = electrode thickness [m]

Validation:
    - J_max for In₀.₂Ga₀.₈N (E_g ≈ 2.63 eV, 200 nm): expected ~3–5 mA/cm²
    - Conservation: ∫G(x)dx × q = J_max (within 5%)
    - Absorptance increases monotonically with thickness
    - Reference baseline: BiVO₄ (E_g = 2.4 eV) gives J_max = 5.43 mA/cm²

Usage:
    python milestone1/step1_light_absorption.py

Output:
    - results/plots/step1_solar_spectrum.{png,pdf}
    - results/plots/step1_absorption_spectrum.{png,pdf}
    - results/plots/step1_light_intensity.{png,pdf}
    - results/plots/step1_generation_rate.{png,pdf}
    - results/plots/step1_absorptance.{png,pdf}
    - results/plots/step1_thickness_study.{png,pdf}
    - results/data/step1_results.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from scipy.interpolate import interp1d

from config import CONST, SEMI, OPS, gan_absorption_spectrum, am15g_spectrum
from utils import (
    setup_plotting,
    save_figure,
    save_data,
    ensure_dirs,
    check_conservation,
)

# ============================================================
# Core Physics Functions
# ============================================================


def photon_flux_from_irradiance(
    wavelengths_nm: np.ndarray,
    spectral_irradiance: np.ndarray,
) -> np.ndarray:
    """
    Convert spectral irradiance to photon flux.

    Each photon carries energy E = hc/λ, so:
        Φ(λ) = I(λ) · λ / (h·c)

    Args:
        wavelengths_nm: Wavelength array [nm].
        spectral_irradiance: Spectral irradiance [W/(m²·nm)].

    Returns:
        Photon flux [photons/(m²·s·nm)].
    """
    lam_m = wavelengths_nm * 1e-9  # nm → m
    E_photon = CONST.h * CONST.c / lam_m  # Energy per photon [J]
    return spectral_irradiance / E_photon


def beer_lambert_intensity(
    x: np.ndarray,
    alpha: float,
    I0: float,
) -> np.ndarray:
    """
    Beer-Lambert law: exponential attenuation of light intensity.

    I(x) = I₀ · exp(−α · x)

    Args:
        x: Depth into material [m].
        alpha: Absorption coefficient [m⁻¹].
        I0: Incident intensity [W/m²].

    Returns:
        Intensity at depth x [W/m²].
    """
    return I0 * np.exp(-alpha * x)


def generation_rate_monochromatic(
    x: np.ndarray,
    alpha: float,
    phi0: float,
) -> np.ndarray:
    """
    Carrier generation rate for monochromatic illumination.

    G(x) = α · Φ₀ · exp(−α · x)

    Each absorbed photon generates one electron-hole pair (IQE = 1 assumed).

    Args:
        x: Depth array [m].
        alpha: Absorption coefficient [m⁻¹].
        phi0: Incident photon flux [photons/(m²·s)].

    Returns:
        Generation rate [m⁻³·s⁻¹].
    """
    return alpha * phi0 * np.exp(-alpha * x)


def generation_rate_spectral(
    x: np.ndarray,
    wavelengths_nm: np.ndarray,
    alpha_values: np.ndarray,
    photon_flux: np.ndarray,
    E_g: float,
) -> np.ndarray:
    """
    Total carrier generation rate integrated over the solar spectrum.

    G(x) = ∫ α(λ) · Φ₀(λ) · exp(−α(λ) · x) dλ

    Only photons with energy > E_g (λ < λ_cutoff) can generate carriers.

    Args:
        x: Depth array [m], shape (N,).
        wavelengths_nm: Wavelength array [nm], shape (M,).
        alpha_values: Absorption coefficient [m⁻¹], shape (M,).
        photon_flux: Incident photon flux [photons/(m²·s·nm)], shape (M,).
        E_g: Effective bandgap [eV].

    Returns:
        Total generation rate [m⁻³·s⁻¹], shape (N,).
    """
    lambda_cutoff = CONST.h * CONST.c / (E_g * CONST.q) * 1e9  # nm
    mask = wavelengths_nm <= lambda_cutoff

    G_total = np.zeros_like(x)
    if not np.any(mask):
        return G_total

    lam_absorbed = wavelengths_nm[mask]
    alpha_absorbed = alpha_values[mask]
    flux_absorbed = photon_flux[mask]

    # Vectorized integration: build 2D array [N_x × N_lambda] then trapezoid
    # This avoids the Python for-loop over depth points
    alpha_2d = alpha_absorbed[np.newaxis, :]  # (1, M')
    flux_2d = flux_absorbed[np.newaxis, :]  # (1, M')
    x_2d = x[:, np.newaxis]  # (N, 1)
    integrand_2d = alpha_2d * flux_2d * np.exp(-alpha_2d * x_2d)  # (N, M')
    G_total = np.trapz(integrand_2d, lam_absorbed, axis=1)

    return G_total


def total_absorbed_photon_flux(
    wavelengths_nm: np.ndarray,
    alpha_values: np.ndarray,
    photon_flux: np.ndarray,
    thickness: float,
    E_g: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate total absorbed photon flux in the semiconductor.

    Uses the analytical integral of Beer-Lambert:
        Φ_abs = ∫ Φ₀(λ) · [1 − exp(−α(λ)·L)] dλ

    This is the total number of photons absorbed per unit area per second.

    Args:
        wavelengths_nm: Wavelengths [nm].
        alpha_values: Absorption coefficient [m⁻¹].
        photon_flux: Photon flux [photons/(m²·s·nm)].
        thickness: Semiconductor thickness [m].
        E_g: Effective bandgap [eV].

    Returns:
        Phi_abs: Total absorbed photon flux [photons/(m²·s)].
        absorptance: Fraction absorbed per wavelength, shape (M,).
    """
    lambda_cutoff = CONST.h * CONST.c / (E_g * CONST.q) * 1e9
    mask = wavelengths_nm <= lambda_cutoff

    absorptance = np.zeros_like(wavelengths_nm)
    absorptance[mask] = 1 - np.exp(-alpha_values[mask] * thickness)

    absorbed_flux = photon_flux * absorptance
    Phi_abs = np.trapz(absorbed_flux, wavelengths_nm)

    return Phi_abs, absorptance


def maximum_photocurrent(Phi_abs: float) -> float:
    """
    Maximum photocurrent density assuming 100% internal quantum efficiency.

    J_max = q · Φ_abs

    Every absorbed photon generates one collected electron (upper bound).

    Args:
        Phi_abs: Absorbed photon flux [photons/(m²·s)].

    Returns:
        J_max: Maximum photocurrent density [A/m²].
    """
    return CONST.q * Phi_abs


# ============================================================
# Main Simulation
# ============================================================


def run_step1(
    solar_irradiance: float | None = None,
    thickness: float | None = None,
    verbose: bool = True,
) -> dict:
    """
    Run the complete light absorption simulation for In₀.₂Ga₀.₈N.

    Computes the spectral generation rate profile G(x) by applying the
    Beer-Lambert law to each wavelength of the AM1.5G spectrum, then
    integrating to get total generation and maximum photocurrent.

    Args:
        solar_irradiance: Override solar irradiance [W/m²]. Default: 1000 W/m².
        thickness: Override electrode thickness [m]. Default: 200 nm.
        verbose: Print results to console.

    Returns:
        Dictionary with results:
            x: Depth array [m], shape (500,).
            G: Total generation rate [m⁻³·s⁻¹], shape (500,).
            G_mono: Monochromatic generation rate [m⁻³·s⁻¹], shape (500,).
            I_mono: Monochromatic intensity [W/m²], shape (500,).
            J_max: Maximum photocurrent density [A/m²].
            Phi_abs: Total absorbed photon flux [photons/(m²·s)].
            absorptance: Spectral absorptance [-], shape (M,).
            wavelengths: Wavelength array [nm], shape (M,).
            alpha: Absorption coefficient on solar grid [m⁻¹], shape (M,).
            photon_flux: Photon flux [photons/(m²·s·nm)], shape (M,).
            spectral_irradiance: Scaled irradiance [W/(m²·nm)], shape (M,).
            thickness: Electrode thickness [m].
            P_solar: Solar irradiance [W/m²].
            E_g: Effective bandgap [eV].
    """
    P_solar = solar_irradiance or OPS.irradiance
    L = thickness or SEMI.thickness
    E_g = SEMI.effective_bandgap

    if verbose:
        print("=" * 60)
        print("Step 1: Light Absorption in In₀.₂Ga₀.₈N Photoelectrode")
        print("=" * 60)
        print(f"  Material:            In₀.₂Ga₀.₈N (x = {SEMI.x_indium})")
        print(f"  Solar irradiance:    {P_solar} W/m²")
        print(f"  Electrode thickness: {L * 1e9:.0f} nm")
        print(f"  Effective bandgap:   {E_g:.3f} eV")
        lambda_g = CONST.h * CONST.c / (E_g * CONST.q) * 1e9
        print(f"  Cutoff wavelength:   {lambda_g:.1f} nm")

    # --- Get spectra ---
    lam_solar, I_solar = am15g_spectrum()
    lam_alpha, alpha_vals = gan_absorption_spectrum(E_g)

    # Scale solar spectrum to desired irradiance
    total_irradiance = np.trapz(I_solar, lam_solar)
    I_solar *= P_solar / total_irradiance

    # Interpolate absorption coefficient onto solar spectrum grid
    alpha_interp_func = interp1d(
        lam_alpha,
        alpha_vals,
        kind="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    alpha_on_solar_grid = alpha_interp_func(lam_solar)

    # Convert irradiance to photon flux
    phi_solar = photon_flux_from_irradiance(lam_solar, I_solar)

    # --- Calculate generation rate profile ---
    x = np.linspace(0, L, 500)
    G = generation_rate_spectral(x, lam_solar, alpha_on_solar_grid, phi_solar, E_g)

    # --- Calculate total absorbed flux and maximum photocurrent ---
    Phi_abs, absorptance = total_absorbed_photon_flux(
        lam_solar,
        alpha_on_solar_grid,
        phi_solar,
        L,
        E_g,
    )
    J_max = maximum_photocurrent(Phi_abs)

    # --- Monochromatic comparison (at representative wavelength) ---
    # Use 400 nm — well within InGaN absorption range
    lam_mono = 400e-9  # m
    alpha_mono = SEMI.alpha_avg
    phi_mono = P_solar / (CONST.h * CONST.c / lam_mono)  # photons/(m²·s) at 400 nm
    I_mono = beer_lambert_intensity(x, alpha_mono, P_solar)
    G_mono = generation_rate_monochromatic(x, alpha_mono, phi_mono)

    if verbose:
        print("\n--- Results ---")
        print(f"  Total absorbed flux: {Phi_abs:.3e} photons/(m²·s)")
        print(f"  Max photocurrent:    {J_max:.2f} A/m² ({J_max / 10:.2f} mA/cm²)")
        if G[0] > 0:
            print(f"  Surface generation:  {G[0]:.3e} m⁻³·s⁻¹")
            print(f"  Back generation:     {G[-1]:.3e} m⁻³·s⁻¹")
            ratio = G[0] / max(G[-1], 1e-10)
            print(f"  G_surface / G_back:  {ratio:.1f}×")

        # Conservation check: ∫G(x)dx should equal Phi_abs
        G_total_integrated = np.trapz(G, x)
        print("\n--- Validation ---")
        check_conservation("Photon flux", Phi_abs, G_total_integrated, tolerance=0.05)

        # Cross-check against expected range
        J_max_mA = J_max / 10  # A/m² → mA/cm²
        if 3.0 <= J_max_mA <= 8.0:
            print(f"  J_max range check:   PASS ({J_max_mA:.2f} mA/cm² within 3–8)")
        else:
            print(f"  J_max range check:   WARNING ({J_max_mA:.2f} mA/cm² outside 3–8)")

    return {
        "x": x,
        "G": G,
        "G_mono": G_mono,
        "I_mono": I_mono,
        "J_max": J_max,
        "Phi_abs": Phi_abs,
        "absorptance": absorptance,
        "wavelengths": lam_solar,
        "alpha": alpha_on_solar_grid,
        "photon_flux": phi_solar,
        "spectral_irradiance": I_solar,
        "thickness": L,
        "P_solar": P_solar,
        "E_g": E_g,
    }


# ============================================================
# Visualization — 6 Publication-Quality Plots
# ============================================================


def plot_results(results: dict) -> None:
    """
    Generate all Step 1 plots (6 total).

    Plots:
        1. AM1.5G solar spectrum with InGaN absorption range
        2. InGaN absorption coefficient spectrum
        3. Light intensity profile (Beer-Lambert I(x)/I₀)
        4. Generation rate profile (linear + log)
        5. Absorptance spectrum
        6. Thickness optimization study (via thickness_study())

    All plots are saved to results/plots/ in PNG and PDF formats.

    Args:
        results: Output dictionary from run_step1().
    """
    plt = setup_plotting()
    ensure_dirs()

    x = results["x"]
    G = results["G"]
    G_mono = results["G_mono"]
    L = results["thickness"]
    E_g = results["E_g"]
    lambda_g = CONST.h * CONST.c / (E_g * CONST.q) * 1e9

    # ---- Plot 1: Solar Spectrum ----
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(
        results["wavelengths"],
        results["spectral_irradiance"] * 1e3,
        color="#F18F01",
        linewidth=1.5,
        label="AM1.5G",
    )
    ax1.axvline(
        x=lambda_g,
        color="#C73E1D",
        linestyle="--",
        linewidth=1.5,
        label=f"In₀.₂Ga₀.₈N cutoff ({lambda_g:.0f} nm)",
    )
    ax1.fill_between(
        results["wavelengths"],
        0,
        results["spectral_irradiance"] * 1e3,
        where=results["wavelengths"] <= lambda_g,
        alpha=0.3,
        color="#2E86AB",
        label="Absorbed range",
    )
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Spectral Irradiance (mW/(m²·nm))")
    ax1.set_title("AM1.5G Solar Spectrum & In₀.₂Ga₀.₈N Absorption Range")
    ax1.set_xlim(280, 1500)
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="upper right")
    save_figure(fig1, "step1_solar_spectrum")

    # ---- Plot 2: Absorption Coefficient Spectrum ----
    lam_a, alpha_a = gan_absorption_spectrum(E_g)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.semilogy(
        lam_a,
        alpha_a * 1e-2,
        color="#A23B72",
        linewidth=2,
        label="In₀.₂Ga₀.₈N (√(E−E_g) model)",
    )
    ax2.axvline(
        x=lambda_g,
        color="#C73E1D",
        linestyle="--",
        label=f"Bandgap cutoff ({lambda_g:.0f} nm)",
    )
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Absorption Coefficient α (cm⁻¹)")
    ax2.set_title("In₀.₂Ga₀.₈N Absorption Coefficient Spectrum")
    ax2.set_xlim(280, 700)
    ax2.set_ylim(1e0, 5e5)
    ax2.legend()
    save_figure(fig2, "step1_absorption_spectrum")

    # ---- Plot 3: Light Intensity Profile (Beer-Lambert) ----
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    x_nm = x * 1e9
    ax3.plot(
        x_nm,
        results["I_mono"] / results["P_solar"],
        linewidth=2,
        color="#2E86AB",
        label=f"Monochromatic (α = {SEMI.alpha_avg:.0e} m⁻¹, λ = 400 nm)",
    )
    ax3.set_xlabel("Depth into In₀.₂Ga₀.₈N (nm)")
    ax3.set_ylabel("Normalized Intensity I(x)/I₀")
    ax3.set_title("Light Intensity vs. Depth (Beer-Lambert Law)")
    ax3.set_xlim(0, L * 1e9)
    ax3.set_ylim(0, 1.05)
    ax3.legend()

    # Annotate 1/e penetration depth
    penetration_depth_nm = 1.0 / SEMI.alpha_avg * 1e9  # nm
    if penetration_depth_nm < L * 1e9:
        ax3.axhline(y=1.0 / np.e, color="gray", linestyle=":", alpha=0.5)
        ax3.axvline(x=penetration_depth_nm, color="gray", linestyle=":", alpha=0.5)
        ax3.annotate(
            f"1/e depth = {penetration_depth_nm:.0f} nm",
            xy=(penetration_depth_nm, 1.0 / np.e),
            xytext=(penetration_depth_nm + 10, 0.55),
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=10,
            color="gray",
        )
    save_figure(fig3, "step1_light_intensity")

    # ---- Plot 4: Generation Rate Profile (Linear + Log) ----
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14, 6))

    # Linear scale
    ax4a.plot(x_nm, G, linewidth=2, color="#2E86AB", label="Spectral (AM1.5G)")
    ax4a.plot(
        x_nm,
        G_mono,
        "--",
        linewidth=1.5,
        color="#A23B72",
        label="Monochromatic (400 nm)",
    )
    ax4a.set_xlabel("Depth into In₀.₂Ga₀.₈N (nm)")
    ax4a.set_ylabel("Generation Rate G(x) (m⁻³·s⁻¹)")
    ax4a.set_title("Carrier Generation Rate (Linear)")
    ax4a.legend()
    ax4a.set_xlim(0, L * 1e9)

    # Log scale
    G_plot = np.maximum(G, 1e10)  # Floor for log plot
    G_mono_plot = np.maximum(G_mono, 1e10)
    ax4b.semilogy(x_nm, G_plot, linewidth=2, color="#2E86AB", label="Spectral (AM1.5G)")
    ax4b.semilogy(
        x_nm,
        G_mono_plot,
        "--",
        linewidth=1.5,
        color="#A23B72",
        label="Monochromatic (400 nm)",
    )
    ax4b.set_xlabel("Depth into In₀.₂Ga₀.₈N (nm)")
    ax4b.set_ylabel("Generation Rate G(x) (m⁻³·s⁻¹)")
    ax4b.set_title("Carrier Generation Rate (Log)")
    ax4b.legend()
    ax4b.set_xlim(0, L * 1e9)

    fig4.suptitle(
        f"Electron-Hole Pair Generation in In₀.₂Ga₀.₈N ({L * 1e9:.0f} nm)",
        fontsize=14,
        y=1.02,
    )
    fig4.tight_layout()
    save_figure(fig4, "step1_generation_rate")

    # ---- Plot 5: Absorptance Spectrum ----
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    ax5.plot(
        results["wavelengths"],
        results["absorptance"] * 100,
        linewidth=2,
        color="#44BBA4",
    )
    ax5.set_xlabel("Wavelength (nm)")
    ax5.set_ylabel("Absorptance (%)")
    ax5.set_title(f"In₀.₂Ga₀.₈N Film Absorptance (thickness = {L * 1e9:.0f} nm)")
    ax5.set_xlim(280, 600)
    ax5.set_ylim(0, 105)
    ax5.axvline(
        x=lambda_g,
        color="#C73E1D",
        linestyle="--",
        label=f"Bandgap ({lambda_g:.0f} nm)",
    )
    ax5.legend()
    save_figure(fig5, "step1_absorptance")

    plt.close("all")
    print("\n✓ All 5 standard plots saved to results/plots/")


# ============================================================
# Parametric Study: Effect of Film Thickness
# ============================================================


def thickness_study() -> None:
    """
    Study the effect of electrode thickness on light absorption and J_max.

    Sweeps thickness from 50 nm to 1000 nm and computes:
        - Normalised generation rate profiles G(x)/G(0) for each thickness
        - Maximum photocurrent J_max(L) showing approach to saturation

    Validates: absorptance increases monotonically with thickness.

    Produces Plot 6: step1_thickness_study.{png,pdf}
    """
    plt = setup_plotting()
    ensure_dirs()

    thicknesses = np.array([50, 100, 200, 300, 500, 1000]) * 1e-9  # nm → m
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    J_max_values = []
    colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51", "#C73E1D"]

    for L, color in zip(thicknesses, colors):
        res = run_step1(thickness=L, verbose=False)
        J_max_values.append(res["J_max"])

        x_nm = res["x"] * 1e9
        G_norm = res["G"] / res["G"][0] if res["G"][0] > 0 else res["G"]
        ax1.plot(x_nm, G_norm, linewidth=2, color=color, label=f"{L * 1e9:.0f} nm")

    # Left: normalised generation profiles
    ax1.set_xlabel("Depth (nm)")
    ax1.set_ylabel("Normalized G(x) / G(0)")
    ax1.set_title("Generation Rate vs. Depth")
    ax1.legend(title="Film thickness")
    ax1.set_xlim(left=0)
    ax1.set_ylim(0, 1.05)

    # Right: J_max vs thickness
    J_max_mA = np.array(J_max_values) / 10  # A/m² → mA/cm²
    ax2.plot(
        thicknesses * 1e9, J_max_mA, "o-", linewidth=2, markersize=8, color="#2E86AB"
    )
    ax2.set_xlabel("Film Thickness (nm)")
    ax2.set_ylabel("Max Photocurrent J_max (mA/cm²)")
    ax2.set_title("Maximum Photocurrent vs. Thickness")
    ax2.set_xlim(0, 1050)

    fig.suptitle(
        "Effect of In₀.₂Ga₀.₈N Film Thickness on Light Absorption",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "step1_thickness_study")
    plt.close("all")

    # Print thickness study results
    print("\n--- Thickness Study Results ---")
    for L, J in zip(thicknesses, J_max_values):
        print(f"  {L * 1e9:6.0f} nm  →  J_max = {J / 10:.2f} mA/cm²")

    # Validate: J_max increases monotonically with thickness
    monotonic = all(
        J_max_values[i] <= J_max_values[i + 1] for i in range(len(J_max_values) - 1)
    )
    status = "PASS" if monotonic else "FAIL"
    print(f"  Monotonicity check: {status}")
    print("✓ Thickness study plot saved to results/plots/")


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    print()

    # --- Main simulation ---
    results = run_step1(verbose=True)

    # --- Save numerical data ---
    save_data(
        "step1_results",
        x=results["x"],
        G=results["G"],
        G_mono=results["G_mono"],
        wavelengths=results["wavelengths"],
        absorptance=results["absorptance"],
        alpha=results["alpha"],
        J_max=np.array([results["J_max"]]),
        Phi_abs=np.array([results["Phi_abs"]]),
        E_g=np.array([results["E_g"]]),
        thickness=np.array([results["thickness"]]),
    )

    # --- Generate all plots ---
    plot_results(results)

    # --- Thickness parametric study (Plot 6) ---
    print("\n")
    thickness_study()

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Step 1 Complete!")
    print(f"  Material:            In₀.₂Ga₀.₈N (x = {SEMI.x_indium})")
    print(f"  Effective bandgap:   {results['E_g']:.3f} eV")
    print(f"  Maximum photocurrent: {results['J_max'] / 10:.2f} mA/cm²")
    print("  Plots:               6 saved to results/plots/")
    print("  Data:                results/data/step1_results.npz")
    print("=" * 60)
