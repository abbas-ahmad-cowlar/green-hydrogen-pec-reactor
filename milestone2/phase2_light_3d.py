"""
Phase 2: 3D Light Absorption
===============================
Milestone 2 · 3D-Step 2

Implements Beer-Lambert photon absorption mapped to the 3D photoanode surface.

Physics:
    I(λ, z_depth) = I₀(λ) · exp(-α(λ) · z_depth)
    G(x,y) = ∫ α(λ) · Φ₀(λ) · [1 - exp(-α(λ) · t)] dλ
    J_ph(x,y) = q · ∫G · η_collection

    The photoanode is a thin film (200 nm In₀.₂Ga₀.₈N) at z = H (top wall).
    Since the film is extremely thin compared to the channel (200 nm vs 1 mm),
    generation is treated as a surface flux rather than volumetric source.

    Uses Gärtner model from M1 Step 2 for charge separation efficiency:
    η_sep = 1 - exp(-α·W) / (1 + α·L_p)

Validated M1 values:
    J_max = 42.1 A/m² (4.21 mA/cm²) — theoretical maximum
    J_ph  = 29.2 A/m² (2.92 mA/cm²) — after collection (~71% efficiency)

Usage:
    python3 milestone2/phase2_light_3d.py  (runs on Windows or WSL2)

Output:
    results/plots/phase2_spectrum_3d.{png,pdf}
    results/plots/phase2_photocurrent_map_3d.{png,pdf}
    results/data/phase2_light_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONST, SEMI, GEOM, OPS, am15g_spectrum, gan_absorption_spectrum


# =============================================================================
# Core Light Absorption Physics
# =============================================================================
def compute_photocurrent_map(
    Nx: int = 50,
    Ny: int = 50,
    P_solar: float = None,
    T: float = None,
    thickness: float = None,
    verbose: bool = True,
) -> dict:
    """
    Compute spatially varying photocurrent density J_ph(x,y) on the
    photoanode surface (z = H, top wall).

    For Phase 2 standalone: uniform J_ph (no spatial variation without
    coupling to species/heat). Spatial variation comes from:
    - Temperature effects (when coupled to Phase 5)
    - Concentration effects (when coupled to Phase 4)

    Uses validated M1 methods:
    - am15g_spectrum() from config.py (Planck blackbody approximation)
    - gan_absorption_spectrum() from config.py (√(E-E_g) direct gap model)
    - Gärtner photocurrent model from Step 2

    Args:
        Nx, Ny: Grid points in x and y on electrode surface.
        P_solar: Solar irradiance [W/m²]. None → OPS.irradiance.
        T: Temperature [K]. None → OPS.T.
        thickness: Electrode thickness [m]. None → SEMI.thickness.
        verbose: Print info.

    Returns:
        dict with photocurrent map and spectral data.
    """
    P = P_solar if P_solar is not None else OPS.irradiance
    T_val = T if T is not None else OPS.T
    L_film = thickness if thickness is not None else SEMI.thickness
    E_g_eff = SEMI.effective_bandgap

    if verbose:
        print("=" * 60)
        print("Phase 2: 3D Light Absorption (InGaN)")
        print("=" * 60)
        print(f"  Irradiance:   {P:.0f} W/m²")
        print(f"  Film:         {L_film*1e9:.0f} nm In₀.₂Ga₀.₈N")
        print(f"  Bandgap:      {E_g_eff:.2f} eV")
        lambda_cutoff = CONST.h * CONST.c / (E_g_eff * CONST.q) * 1e9
        print(f"  λ_cutoff:     {lambda_cutoff:.0f} nm")

    # ---- Solar spectrum from config.py ----
    wavelengths, spectral_irradiance = am15g_spectrum()

    # Scale to requested irradiance (am15g_spectrum normalises to ~1000 W/m²)
    total_power = np.trapz(spectral_irradiance, wavelengths)
    if total_power > 0:
        spectral_irradiance *= P / total_power

    # ---- Absorption coefficient from config.py ----
    abs_wavelengths, alpha_m = gan_absorption_spectrum(E_g_eff)

    # Interpolate absorption onto spectrum wavelengths
    alpha_interp = np.interp(wavelengths, abs_wavelengths, alpha_m, left=0, right=0)

    # ---- Photon flux: Φ(λ) = I(λ) · λ / (h·c) [photons/(m²·s·nm)] ----
    lam_m = wavelengths * 1e-9
    photon_energy = np.divide(
        CONST.h * CONST.c,
        lam_m,
        out=np.full_like(lam_m, 1e-20),
        where=lam_m > 0,
    )
    Phi_spec = np.divide(
        spectral_irradiance,
        photon_energy,
        out=np.zeros_like(spectral_irradiance),
        where=photon_energy > 0,
    )

    # ---- Absorbed photon flux ----
    absorptance = 1.0 - np.exp(-alpha_interp * L_film)
    Phi_absorbed = Phi_spec * absorptance
    Phi_total = np.trapz(Phi_absorbed, wavelengths)

    # Maximum photocurrent (all absorbed photons → current)
    J_max = CONST.q * Phi_total

    # Total incident photon flux (for efficiency calc)
    Phi_incident = np.trapz(Phi_spec, wavelengths)
    eta_abs = Phi_total / max(Phi_incident, 1e-20) * 100

    if verbose:
        print("\n  --- Spectral Results ---")
        print(f"  Incident photon flux: {Phi_incident:.3e} photons/(m²·s)")
        print(f"  Absorbed photon flux: {Phi_total:.3e} photons/(m²·s)")
        print(f"  Absorption efficiency: {eta_abs:.1f}%")
        print(f"  J_max (theoretical):  {J_max:.1f} A/m² ({J_max/10:.2f} mA/cm²)")

    # ---- Gärtner model for charge separation ----
    V_T = CONST.k_B * T_val / CONST.q
    n_i = SEMI.n_i(T_val)
    V_bi = V_T * np.log(SEMI.N_D / max(n_i, 1e-50))

    # At zero applied bias, band bending = V_bi
    V_bend = V_bi
    if V_bend > 0:
        eps = SEMI.epsilon_r * CONST.epsilon_0
        W_depl = np.sqrt(2 * eps * V_bend / (CONST.q * SEMI.N_D))
        W_depl = min(W_depl, L_film)
        L_p = SEMI.L_p(T_val)
        # Scalar α_avg approximation (see docs/approximations.md §10):
        # Uses wavelength-averaged α instead of spectral α(λ) integration.
        # Valid for InGaN above bandgap where α is relatively flat (~10⁵ cm⁻¹).
        alpha_avg = SEMI.alpha_avg

        # Gärtner: η_sep = 1 - exp(-α·W) / (1 + α·L_p)
        aW = alpha_avg * W_depl
        aLp = alpha_avg * L_p
        if aLp > 0:
            eta_sep = 1.0 - np.exp(-aW) / (1.0 + aLp)
        else:
            eta_sep = 1.0 - np.exp(-aW)
    else:
        eta_sep = 0.0
        W_depl = 0.0
        L_p = 0.0

    J_ph = J_max * eta_sep

    if verbose:
        print("\n  --- Gärtner Model ---")
        print(f"  V_bi:                 {V_bi:.2f} V")
        print(f"  W_depletion:          {W_depl*1e9:.1f} nm")
        print(f"  L_p (diffusion):      {L_p*1e9:.1f} nm")
        print(f"  η_separation:         {eta_sep*100:.1f}%")
        print(f"  J_ph (Gärtner):       {J_ph:.1f} A/m² ({J_ph/10:.2f} mA/cm²)")

    # ---- Photocurrent map on electrode surface ----
    x_elec = np.linspace(0, GEOM.length, Nx)
    y_elec = np.linspace(0, GEOM.width, Ny)
    X_elec, Y_elec = np.meshgrid(x_elec, y_elec)

    # Baseline: uniform photocurrent over electrode area
    J_ph_map = np.ones_like(X_elec) * J_ph

    if verbose:
        print("\n  --- Surface Map ---")
        print(f"  Electrode: {GEOM.length*1e3:.0f} × {GEOM.width*1e3:.0f} mm")
        print(f"  Grid: {Nx} × {Ny}")
        print(f"  J_ph (uniform): {J_ph:.1f} A/m² ({J_ph/10:.2f} mA/cm²)")

    return {
        "x_elec": x_elec,
        "y_elec": y_elec,
        "X_elec": X_elec,
        "Y_elec": Y_elec,
        "J_ph_map": J_ph_map,
        "J_ph_mA_map": J_ph_map / 10.0,
        "J_max": J_max,
        "J_max_mA": J_max / 10.0,
        "J_ph": J_ph,
        "J_ph_mA": J_ph / 10.0,
        "Phi_total": Phi_total,
        "eta_abs": eta_abs,
        "eta_sep": eta_sep,
        "W_depl": W_depl,
        "wavelengths": wavelengths,
        "spectral_irradiance": spectral_irradiance,
        "alpha_interp": alpha_interp,
        "absorptance": absorptance,
        "Phi_spec": Phi_spec,
        "thickness": L_film,
        "P_solar": P,
    }


# =============================================================================
# Visualization
# =============================================================================
def plot_results(results, verbose=True):
    """Generate Phase 2 plots (2 figures)."""
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    wl = results["wavelengths"]
    E_g = SEMI.effective_bandgap
    cutoff = CONST.h * CONST.c / (E_g * CONST.q) * 1e9

    # ---- Plot 1: Spectrum, Absorption, Absorptance ----
    fig1, (ax1a, ax1b, ax1c) = plt.subplots(3, 1, figsize=(12, 12))

    # Spectral irradiance
    ax1a.fill_between(wl, results["spectral_irradiance"], alpha=0.3, color="#F18F01")
    ax1a.plot(wl, results["spectral_irradiance"], linewidth=2, color="#F18F01")
    ax1a.axvline(
        x=cutoff,
        color="red",
        linestyle="--",
        alpha=0.5,
        label=f"InGaN cutoff ({cutoff:.0f} nm)",
    )
    ax1a.set_xlabel("Wavelength (nm)")
    ax1a.set_ylabel("Spectral Irradiance (W/m²/nm)")
    ax1a.set_title("AM1.5G Solar Spectrum")
    ax1a.legend()

    # Absorption coefficient
    mask = results["alpha_interp"] > 0
    ax1b.semilogy(
        wl[mask],
        results["alpha_interp"][mask],
        linewidth=2,
        color="#2E86AB",
    )
    ax1b.axvline(x=cutoff, color="red", linestyle="--", alpha=0.5)
    ax1b.set_xlabel("Wavelength (nm)")
    ax1b.set_ylabel("α (m⁻¹)")
    ax1b.set_title(f"InGaN Absorption Coefficient (E_g = {E_g:.2f} eV)")

    # Absorptance
    ax1c.fill_between(wl, results["absorptance"] * 100, alpha=0.3, color="#C73E1D")
    ax1c.plot(wl, results["absorptance"] * 100, linewidth=2, color="#C73E1D")
    ax1c.axvline(x=cutoff, color="red", linestyle="--", alpha=0.5)
    ax1c.set_xlabel("Wavelength (nm)")
    ax1c.set_ylabel("Absorptance (%)")
    ax1c.set_title(
        f"Film Absorptance ({results['thickness']*1e9:.0f} nm, "
        f"η_abs = {results['eta_abs']:.1f}%)"
    )

    fig1.tight_layout()
    save_figure(fig1, "phase2_spectrum_3d")

    # ---- Plot 2: Photocurrent Map ----
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 5))

    X_mm = results["X_elec"] * 1e3
    Y_mm = results["Y_elec"] * 1e3
    J_map = results["J_ph_mA_map"]

    c2a = ax2a.pcolormesh(X_mm, Y_mm, J_map, cmap="YlOrRd", shading="auto")
    plt.colorbar(c2a, ax=ax2a, label="J_ph (mA/cm²)")
    ax2a.set_xlabel("x (mm)")
    ax2a.set_ylabel("y (mm)")
    ax2a.set_title("Photocurrent Density on Electrode Surface")
    ax2a.set_aspect("equal")

    # Cross-section at mid-y
    iy_mid = len(results["y_elec"]) // 2
    ax2b.plot(
        results["x_elec"] * 1e3,
        J_map[iy_mid, :],
        linewidth=2,
        color="#C73E1D",
    )
    ax2b.set_xlabel("x (mm)")
    ax2b.set_ylabel("J_ph (mA/cm²)")
    ax2b.set_title("Photocurrent Along Electrode (y = center)")
    ax2b.axhline(
        y=np.mean(J_map),
        color="gray",
        linestyle="--",
        alpha=0.5,
        label=f"Mean: {np.mean(J_map):.2f} mA/cm²",
    )
    ax2b.legend()

    fig2.suptitle(
        f"3D PEC — Light Absorption (P = {results['P_solar']:.0f} W/m², "
        f"t = {results['thickness']*1e9:.0f} nm)",
        fontsize=13,
        y=1.02,
    )
    fig2.tight_layout()
    save_figure(fig2, "phase2_photocurrent_map_3d")

    plt.close("all")
    if verbose:
        print("\n  ✓ All Phase 2 plots saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    print()
    results = compute_photocurrent_map(verbose=True)
    plot_results(results, verbose=True)

    # Save data
    save_data(
        "phase2_light_3d",
        J_max=np.array([results["J_max"]]),
        J_ph=np.array([results["J_ph"]]),
        eta_abs=np.array([results["eta_abs"]]),
        eta_sep=np.array([results["eta_sep"]]),
        W_depl=np.array([results["W_depl"]]),
        wavelengths=results["wavelengths"],
        absorptance=results["absorptance"],
    )

    print("\n" + "=" * 60)
    print("Phase 2 Complete! 3D light absorption computed.")
    print(f"  J_max = {results['J_max_mA']:.2f} mA/cm²")
    print(f"  J_ph  = {results['J_ph_mA']:.2f} mA/cm²")
    print(f"  η_abs = {results['eta_abs']:.1f}%")
    print(f"  η_sep = {results['eta_sep']*100:.1f}%")
    print("=" * 60)
