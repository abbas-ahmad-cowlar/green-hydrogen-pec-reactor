"""
PEC Reactor Simulation — Configuration
========================================
Material properties for In₀.₂Ga₀.₈N photoanode in seawater electrolyte.
Contextualized for Kenya coastal conditions.

This config is shared by both milestone1/ (1D+2D) and milestone2/ (3D) modules.

Material System: In₀.₂Ga₀.₈N (x_In = 0.2)
    Effective bandgap: ~2.6 eV (via Vegard + bowing)
    Absorption edge: ~477 nm
    Crystal structure: wurtzite (direct bandgap)

References:
    [1] Wu, J. (2009). J. Appl. Phys., 106, 011101. — InGaN bowing parameter, bandgaps.
    [2] Muth, J.F. et al. (1997). Appl. Phys. Lett., 71, 2572. — GaN absorption coefficient.
    [3] Brown, G.F. et al. (2010). Solar Energy Mater. Solar Cells, 94, 478. — InGaN for PEC.
    [4] Kibria, M.G. et al. (2016). Nat. Commun., 7, 12201. — InGaN PEC water splitting.
    [5] Moses, P.G. & Van de Walle, C.G. (2010). Appl. Phys. Lett., 96, 021908. — Band alignment.
    [6] Morkoc, H. (2008). Handbook of Nitride Semiconductors. Wiley. — Carrier transport.
    [7] Ager, J.W. et al. (2008). Phys. Status Solidi C, 5, No. 6. — InGaN for solar.
    [8] Fujii, K. et al. (2005). J. Phys. Chem. B, 109, 17017. — GaN PEC flat-band.
    [9] Standard oceanographic values (UNESCO, 1981) — Seawater properties.
    [10] Trasatti, S. (1984). Electrochim. Acta, 29, 1503. — OER/CER kinetics.
"""

from dataclasses import dataclass
import numpy as np


# =============================================================================
# Physical Constants
# =============================================================================
@dataclass(frozen=True)
class PhysicalConstants:
    """Fundamental physical constants (SI units). Source: NIST CODATA 2018."""

    q: float = 1.602176634e-19  # Elementary charge [C]
    k_B: float = 1.380649e-23  # Boltzmann constant [J/K]
    h: float = 6.62607015e-34  # Planck constant [J·s]
    c: float = 2.99792458e8  # Speed of light [m/s]
    F: float = 96485.33212  # Faraday constant [C/mol]
    R: float = 8.314462618  # Gas constant [J/(mol·K)]
    epsilon_0: float = 8.8541878128e-12  # Vacuum permittivity [F/m]
    N_A: float = 6.02214076e23  # Avogadro's number [1/mol]


CONST = PhysicalConstants()


# =============================================================================
# Semiconductor Properties — In₀.₂Ga₀.₈N Photoanode
# =============================================================================
@dataclass
class SemiconductorProperties:
    """
    In₀.₂Ga₀.₈N photoelectrode material properties.

    Material system: InₓGa₁₋ₓN with x = 0.2
    Effective bandgap: ~2.6 eV (direct, wurtzite) → λ_cutoff ~ 477 nm
    Crystal structure: wurtzite, n-type (unintentional + Si doping)

    Bandgap tuning via bowing equation [1]:
        E_g(x) = x·E_g(InN) + (1−x)·E_g(GaN) − b·x·(1−x)
        b = 1.43 eV (Wu, 2009)

    Known limitation: Carrier lifetime (τ_n, τ_p) for In₀.₂Ga₀.₈N is poorly
    characterized in literature. We use τ = 1 ns as a conservative estimate.
    Sensitivity to this parameter will be quantified in parametric studies.
    """

    # --- Band Structure ---
    # E_g is set to match effective_bandgap for x_indium=0.2; use effective_bandgap property
    # for all physics calculations. [1] Wu (2009), bowing parameter b=1.43 eV.
    E_g: float = 3.4  # Pure GaN band gap [eV] — reference endpoint [1]
    chi: float = 4.1  # Electron affinity [eV] — GaN value [6], InN ~5.6 eV
    epsilon_r: float = 9.8  # Relative permittivity — interpolated In₀.₂Ga₀.₈N
    # GaN: 8.9, InN: 15.3 → linear interp: 8.9+0.2×6.4 [6]

    # --- Carrier Transport ---
    # Alloy scattering reduces mobility significantly from pure GaN values.
    # Interpolation with alloy scattering factor [6, 7]:
    #   μ_n(InGaN) ≈ μ_n(GaN) × (1 − x)^0.5 reduced by alloy scattering
    #   Literature: ~100–200 cm²/Vs for x=0.2 [3, 7]
    mu_n: float = 150e-4  # Electron mobility [m²/(V·s)] — ~150 cm²/Vs [6, 7]
    mu_p: float = 6e-4  # Hole mobility [m²/(V·s)] — ~6 cm²/Vs [6]
    tau_n: float = 1e-9  # Electron lifetime [s] — conservative estimate [4]
    tau_p: float = 1e-9  # Hole lifetime [s] — conservative estimate [4]

    # --- Doping ---
    # Typical n-type InGaN: unintentional + Si doping gives N_D ~ 10^17–10^18 cm⁻³ [3, 4]
    N_D: float = 1e18 * 1e6  # Donor concentration [m⁻³] — 10^18 cm⁻³ [4]
    N_A_doping: float = 0.0  # Acceptor concentration [m⁻³] — n-type, no p-doping

    # --- Optical ---
    # Above-bandgap absorption coefficient for InGaN is ~10^5 cm⁻¹ [2, 3]
    alpha_avg: float = 1e5 * 1e2  # Average absorption coefficient [m⁻¹] — 10^5 cm⁻¹ [2]
    n_refract: float = 2.4  # Refractive index at band edge — InGaN x=0.2 [6]

    # --- Electrode ---
    thickness: float = 200e-9  # Electrode thickness [m] — 200 nm default
    # Flat-band potential for InGaN in seawater (pH 8.1):
    # V_fb(pH) = V_fb(pH=0) − 0.059 × pH [8]
    # GaN V_fb(pH=0) ≈ −0.42 V vs RHE [8, Fujii et al.]
    # In₀.₂Ga₀.₈N shifts slightly anodic; using −0.42 V as base
    # V_fb(pH=8.1) = −0.42 − 0.059 × 8.1 = −0.90 V vs RHE
    V_fb: float = -0.90  # Flat band potential [V vs RHE] at pH 8.1 [8]

    # --- Indium Fraction ---
    x_indium: float = 0.2  # Indium fraction in InₓGa₁₋ₓN alloy [confirmed]

    # --- Intrinsic Carrier Concentration ---
    # n_i = sqrt(N_c * N_v) * exp(-E_g / 2kT)
    # For E_g = 2.6 eV at 300 K: n_i ≈ 3.3e-4 cm⁻³ (extremely small for wide bandgap)
    # N_c(GaN) ≈ 2.3e18 cm⁻³, N_v(GaN) ≈ 4.6e19 cm⁻³ [6]
    # n_i = sqrt(2.3e18 * 4.6e19) * exp(-2.6/(2*0.02585)) ≈ 3.3e-4 cm⁻³
    n_i_base: float = (
        3.3e-4 * 1e6
    )  # Intrinsic carrier concentration [m⁻³] for E_g~2.6 eV

    def n_i(self, T: float = 298.15) -> float:
        """
        Temperature-dependent intrinsic carrier concentration [m⁻³].

        Uses Boltzmann scaling from the reference value at 298.15 K:
            n_i(T) = n_i(T_ref) × exp(−E_g·q/(2k_B) × (1/T − 1/T_ref))

        Args:
            T: Temperature [K].

        Returns:
            Intrinsic carrier concentration [m⁻³].
        """
        E_g_eff = self.effective_bandgap
        T_ref = 298.15
        return self.n_i_base * np.exp(
            -CONST.q * E_g_eff / (2 * CONST.k_B) * (1.0 / T - 1.0 / T_ref)
        )

    @property
    def effective_bandgap(self) -> float:
        """
        Calculate effective band gap of InₓGa₁₋ₓN [eV].

        Uses the Vegard interpolation with bowing parameter b = 1.43 eV [1]:
            E_g(x) = x·E_g(InN) + (1−x)·E_g(GaN) − b·x·(1−x)

        Returns:
            Effective bandgap in eV. For x=0.2: ~2.60 eV.
        """
        E_g_InN = 0.7  # Band gap of InN [eV] [1]
        E_g_GaN = 3.4  # Band gap of GaN [eV] [1]
        b = 1.43  # Bowing parameter [eV] [1, Wu 2009]
        return (
            self.x_indium * E_g_InN
            + (1 - self.x_indium) * E_g_GaN
            - b * self.x_indium * (1 - self.x_indium)
        )

    def D_n_calc(self, T: float = 298.15) -> float:
        """Electron diffusion coefficient via Einstein relation: D = μkT/q [m²/s]."""
        return self.mu_n * CONST.k_B * T / CONST.q

    def D_p_calc(self, T: float = 298.15) -> float:
        """Hole diffusion coefficient via Einstein relation: D = μkT/q [m²/s]."""
        return self.mu_p * CONST.k_B * T / CONST.q

    def L_p(self, T: float = 298.15) -> float:
        """Hole diffusion length: L_p = sqrt(D_p × τ_p) [m]."""
        return np.sqrt(self.D_p_calc(T) * self.tau_p)

    def L_n(self, T: float = 298.15) -> float:
        """Electron diffusion length: L_n = sqrt(D_n × τ_n) [m]."""
        return np.sqrt(self.D_n_calc(T) * self.tau_n)

    def depletion_width(self, V_applied: float = 0.0, T: float = 298.15) -> float:
        """
        Depletion width at semiconductor–electrolyte interface [m].

        W = sqrt(2·ε·V_bend / (q·N_D))

        The band bending V_bend at equilibrium equals the built-in potential
        V_bi = kT/q × ln(N_D/n_i). Applied bias modifies the bending:
            V_bend = V_bi − V_applied  (for zero at flat-band)

        For the PEC context, V_applied is the electrode potential vs RHE.
        Positive V_applied (anodic bias) increases depletion.

        Args:
            V_applied: Applied bias voltage [V vs RHE]. Positive = anodic.
            T: Temperature [K].

        Returns:
            Depletion width in metres. Returns 0 if no depletion (accumulation).
        """
        V_T = CONST.k_B * T / CONST.q
        n_i = self.n_i(T)
        V_bi = V_T * np.log(self.N_D / max(n_i, 1e-50))
        # Band bending: at V_applied=0, we have full V_bi bending
        # Positive V_applied (anodic) adds to band bending
        V_bend = V_bi + V_applied
        if V_bend <= 0:
            return 0.0
        eps = self.epsilon_r * CONST.epsilon_0
        return np.sqrt(2 * eps * V_bend / (CONST.q * self.N_D))


SEMI = SemiconductorProperties()


# =============================================================================
# Solar and Absorption Spectra Functions
# =============================================================================
def am15g_spectrum():
    """
    Simplified AM1.5G solar spectrum using Planck blackbody approximation.

    Approximates the ASTM G173-03 reference spectrum by modelling the sun
    as a 5778 K blackbody scaled to ~1000 W/m² total irradiance, with
    atmospheric UV absorption below 300 nm.

    Returns:
        wavelengths: Wavelength array [nm], 280–2500 nm in 10 nm steps.
        spectral_irradiance: Spectral irradiance [W/(m²·nm)].

    Known limitation:
        Does not include Fraunhofer absorption lines or O₂/H₂O atmospheric
        bands. Acceptable for integrated photocurrent calculations but not
        for narrow-band spectral analysis.
    """
    wavelengths = np.arange(280, 2501, 10, dtype=float)  # 280–2500 nm
    T_sun = 5778.0  # Sun surface temperature [K]
    lam_m = wavelengths * 1e-9
    spectral_irradiance = np.zeros_like(wavelengths)
    for i, lam in enumerate(lam_m):
        # Planck spectral radiance B(λ, T)
        B = (2 * CONST.h * CONST.c**2 / lam**5) / (
            np.exp(CONST.h * CONST.c / (lam * CONST.k_B * T_sun)) - 1
        )
        spectral_irradiance[i] = B * 2.16e-5  # Solid angle factor for sun
    spectral_irradiance *= 1e-9  # Convert W/(m²·m) → W/(m²·nm)
    # Atmospheric UV absorption below 300 nm
    uv_mask = wavelengths < 300
    spectral_irradiance[uv_mask] *= 0.01
    return wavelengths, spectral_irradiance


def gan_absorption_spectrum(E_g_eff: float = None):
    """
    Wavelength-dependent absorption coefficient for InₓGa₁₋ₓN.

    Uses a physics-based model for a direct-bandgap semiconductor [2, 3]:
        - Above bandgap (E > E_g): α(E) = A₀ × √(E − E_g)
          where A₀ ≈ 1×10⁵ cm⁻¹·eV⁻⁰·⁵ (typical for III-nitrides) [2]
        - Below bandgap (E < E_g): Urbach tail
          α(E) = α_edge × exp((E − E_g) / E_U)
          where E_U ≈ 50 meV (Urbach energy for InGaN) [3]
        - Saturation cap at ~2×10⁵ cm⁻¹ (deep UV) [2]

    Args:
        E_g_eff: Effective bandgap [eV]. If None, uses SEMI.effective_bandgap.

    Returns:
        wavelengths: Wavelength array [nm], 280–1000 nm.
        alpha_m: Absorption coefficient [m⁻¹].

    Design rationale:
        The √(E − E_g) model is physically correct for direct-gap semiconductors
        near the band edge. This replaces the previous step-function approximation
        which overestimated absorption near the band edge and lacked a sub-bandgap
        tail. The Urbach tail captures defect and phonon-assisted absorption below
        the bandgap, relevant for InGaN alloys with compositional disorder.
    """
    if E_g_eff is None:
        E_g_eff = SEMI.effective_bandgap

    wavelengths = np.arange(280, 1001, 2, dtype=float)  # nm, 2 nm resolution
    photon_energy = CONST.h * CONST.c / (wavelengths * 1e-9) / CONST.q  # eV

    # Model parameters (III-nitride literature values)
    A0 = 1.0e5  # Absorption strength [cm⁻¹·eV⁻⁰·⁵] [2, Muth 1997]
    E_U = 0.050  # Urbach energy [eV] — typical InGaN [3]
    alpha_max = 2.0e5  # Saturation cap [cm⁻¹] for deep UV [2]

    alpha_cm = np.zeros_like(wavelengths)

    # Above bandgap: direct-gap absorption
    above_gap = photon_energy >= E_g_eff
    alpha_cm[above_gap] = A0 * np.sqrt(photon_energy[above_gap] - E_g_eff)

    # Saturation cap for very high-energy photons
    alpha_cm = np.minimum(alpha_cm, alpha_max)

    # Below bandgap: Urbach tail
    below_gap = photon_energy < E_g_eff
    alpha_edge = A0 * 0.01  # Small value at the band edge for continuity
    alpha_cm[below_gap] = alpha_edge * np.exp(
        (photon_energy[below_gap] - E_g_eff) / E_U
    )

    alpha_m = alpha_cm * 1e2  # Convert cm⁻¹ → m⁻¹
    return wavelengths, alpha_m


# =============================================================================
# Electrolyte Properties — Seawater
# =============================================================================
@dataclass
class ElectrolyteProperties:
    """
    Seawater electrolyte properties for Kenya coastal conditions.

    Composition: ~0.5 M NaCl, pH ~8.1, salinity 35 psu.
    Key difference from lab electrolytes (e.g., 0.5 M KOH):
        - Lower pH (8.1 vs 13.7)
        - Lower conductivity (5 vs 10.5 S/m)
        - Cl⁻ ions enable competing Chlorine Evolution Reaction (CER)

    Source: Standard oceanographic values (UNESCO, 1981) [9].
    """

    # --- General ---
    pH: float = 8.1  # Seawater pH [9]
    temperature: float = 298.15  # Operating temperature [K] — 25°C
    conductivity: float = 5.0  # Ionic conductivity [S/m] [9]
    density: float = 1025.0  # Density [kg/m³] [9]
    viscosity: float = 1.08e-3  # Dynamic viscosity [Pa·s] [9]
    kinematic_viscosity: float = 1.05e-6  # Kinematic viscosity [m²/s] [9]

    # --- Ion Concentrations [9] ---
    c_Na: float = 468.0  # Na⁺ concentration [mol/m³] (~0.468 M)
    c_Cl: float = 546.0  # Cl⁻ concentration [mol/m³] (~0.546 M)
    c_OH: float = 1.26e-3  # OH⁻ concentration [mol/m³] (from pH 8.1)
    c_Mg: float = 53.0  # Mg²⁺ concentration [mol/m³]
    c_Ca: float = 10.3  # Ca²⁺ concentration [mol/m³]
    c_SO4: float = 28.2  # SO₄²⁻ concentration [mol/m³]

    # --- Diffusion Coefficients (dilute, 25°C) [standard electrochemistry tables] ---
    D_OH: float = 5.3e-9  # OH⁻ diffusion coefficient [m²/s]
    D_Cl: float = 2.03e-9  # Cl⁻ diffusion coefficient [m²/s]
    D_O2: float = 2.1e-9  # Dissolved O₂ diffusion coefficient [m²/s]
    D_H2: float = 4.5e-9  # Dissolved H₂ diffusion coefficient [m²/s]
    D_Cl2: float = 1.38e-9  # Dissolved Cl₂ diffusion coefficient [m²/s]

    # --- Solubility [standard electrochemistry tables] ---
    c_O2_sat: float = 0.25  # O2 saturation concentration [mol/m3]
    c_H2_sat: float = 0.78  # H2 saturation concentration [mol/m3]
    c_Cl2_sat: float = 0.09  # Cl2 saturation concentration in seawater [mol/m3]

    # --- Thermal Properties (seawater at 25C, 35 psu) [UNESCO, 1981] ---
    c_p: float = 3993.0  # Specific heat capacity [J/(kg.K)]
    k_thermal: float = 0.596  # Thermal conductivity [W/(m.K)]

    @property
    def thermal_diffusivity(self) -> float:
        """Thermal diffusivity alpha = k / (rho * c_p) [m2/s]."""
        return self.k_thermal / (self.density * self.c_p)


ELEC = ElectrolyteProperties()


# =============================================================================
# Electrochemical Reaction Kinetics
# =============================================================================
@dataclass
class OERKinetics:
    """
    Oxygen Evolution Reaction: 4OH⁻ → O₂ + 2H₂O + 4e⁻.

    E⁰ = 1.23 V vs RHE (thermodynamic, pH-independent on RHE scale).
    j₀ for InGaN photoanode: ~10⁻⁸ A/cm² — typical metal oxide/nitride [10].
    """

    E0: float = 1.23  # Standard potential [V vs RHE] [10, Trasatti]
    j0: float = 1e-8 * 1e4  # Exchange current density [A/m²] [10]
    alpha_a: float = 0.5  # Anodic transfer coefficient [10]
    alpha_c: float = 0.5  # Cathodic transfer coefficient [10]
    n_electrons: int = 4  # Electrons transferred per O₂


@dataclass
class HERKinetics:
    """
    Hydrogen Evolution Reaction: 2H₂O + 2e⁻ → H₂ + 2OH⁻.

    Occurs at the dark Pt cathode (Type 2 PEC-E configuration).
    j₀ for Pt cathode: ~10⁻³ A/cm² — well-characterized [10].
    """

    E0: float = 0.0  # Standard potential [V vs RHE] [10]
    j0: float = 1e-3 * 1e4  # Exchange current density [A/m²] (Pt) [10]
    alpha_a: float = 0.5  # [10]
    alpha_c: float = 0.5  # [10]
    n_electrons: int = 2  # Electrons transferred per H₂


@dataclass
class CERKinetics:
    """
    Chlorine Evolution Reaction: 2Cl⁻ → Cl₂ + 2e⁻.

    This is the COMPETING anodic reaction in seawater. Despite OER being
    thermodynamically favored (1.23 V vs 1.36 V), CER has kinetic advantages
    on certain surfaces due to the 2-electron (vs 4-electron for OER) pathway.

    Faradaic efficiency for O₂ (and thus H₂): η_F = j_OER / (j_OER + j_CER).

    j₀ for CER on InGaN: ~10⁻⁵ A/cm² — estimated from Pt/metal oxide
    literature, as InGaN-specific CER kinetics are poorly characterized.

    Known limitation: CER kinetics on InGaN are not well studied. We use
    literature values for Pt/metal oxide electrodes as proxy. Sensitivity
    analysis will quantify the impact of this uncertainty.
    """

    E0: float = 1.36  # Standard potential [V vs RHE] [10]
    j0: float = 1e-5 * 1e4  # Exchange current density [A/m²] [10, proxy]
    alpha_a: float = 0.5  # [10]
    alpha_c: float = 0.5  # [10]
    n_electrons: int = 2  # Electrons transferred per Cl₂


OER = OERKinetics()
HER = HERKinetics()
CER = CERKinetics()


# =============================================================================
# Reactor Geometry
# =============================================================================
@dataclass
class ReactorGeometry:
    """
    Parallel-plate channel PEC reactor geometry.

    Configuration: Type 2 (PEC-E) — photoanode (InGaN) on top,
    dark Pt cathode on bottom, seawater flowing through channel.

    Default dimensions from Pérez Torres et al. (2025) and Moss et al. (2021).
    """

    # --- 2D Cross-Section ---
    length: float = 0.01  # Channel length [m] — 1 cm
    height: float = 0.001  # Channel height [m] — 1 mm (inter-electrode gap)

    # --- 3D Extension ---
    width: float = 0.01  # Channel width [m] — 1 cm
    inlet_diameter: float = 0.001  # Inlet port diameter [m]
    outlet_diameter: float = 0.001

    # --- Electrode ---
    electrode_area: float = 1e-4  # Active electrode area [m²] — 1 cm²


GEOM = ReactorGeometry()


# =============================================================================
# Operating Conditions
# =============================================================================
@dataclass
class OperatingConditions:
    """
    Default operating conditions — Kenya coastal deployment.

    Solar irradiance: AM1.5G standard (1000 W/m²) for benchmarking;
    Kenya average (~850 W/m²) for deployment projections.
    """

    T: float = 298.15  # Temperature [K]
    irradiance: float = 1000.0  # Solar irradiance [W/m²] — AM1.5G standard
    irradiance_kenya: float = 850.0  # Average Kenya coastal irradiance [W/m²]
    flow_rate: float = 1e-6  # Volumetric flow rate [m³/s]
    V_applied_min: float = 0.0  # Voltage sweep start [V vs RHE]
    V_applied_max: float = 2.0  # Voltage sweep end [V vs RHE]
    V_applied_steps: int = 50  # Number of voltage steps


OPS = OperatingConditions()


# =============================================================================
# Scale-Up Parameters
# =============================================================================
@dataclass
class ScaleUpParams:
    """
    Parameters for 5 tonnes/day hydrogen production target (Kenya coast).

    Methodology adapted from Karthikeyan et al. (2025) —
    1,000 kg/day is the primary benchmark; 5,000 kg/day is stretch target.
    """

    H2_target_kg_day: float = 5000.0  # Target H₂ production [kg/day]
    H2_molar_mass: float = 2.016e-3  # H₂ molar mass [kg/mol]
    hours_sunlight_kenya: float = 6.0  # Effective peak sun hours per day (Kenya coast)


SCALE = ScaleUpParams()


# =============================================================================
# Numerical Parameters
# =============================================================================
@dataclass
class NumericalParams:
    """Solver and mesh parameters for FEniCSx simulations."""

    # 1D mesh
    n_points_1d: int = 200

    # 2D mesh
    nx_2d: int = 100
    ny_2d: int = 50

    # Convergence
    max_iter_gummel: int = 100
    tol_gummel: float = 1e-6
    max_iter_picard: int = 50
    tol_picard: float = 1e-4

    # Under-relaxation
    omega: float = 0.3


NUM = NumericalParams()


# =============================================================================
# Print Summary
# =============================================================================
def print_config_summary():
    """Print a summary of the current In₀.₂Ga₀.₈N / seawater configuration."""
    E_g_eff = SEMI.effective_bandgap
    lambda_cutoff = CONST.h * CONST.c / (E_g_eff * CONST.q) * 1e9

    print("=" * 60)
    print("PEC Simulation Configuration — In₀.₂Ga₀.₈N / Seawater")
    print("=" * 60)
    print(f"\n--- Semiconductor: In₀.₂Ga₀.₈N (x = {SEMI.x_indium}) ---")
    print(f"  Effective bandgap:  {E_g_eff:.2f} eV")
    print(f"  Absorption edge:    {lambda_cutoff:.0f} nm")
    print(f"  Thickness:          {SEMI.thickness * 1e9:.0f} nm")
    print(f"  Electron mobility:  {SEMI.mu_n * 1e4:.0f} cm²/Vs")
    print(f"  Hole mobility:      {SEMI.mu_p * 1e4:.0f} cm²/Vs")
    print(f"  Donor conc.:        {SEMI.N_D:.1e} m⁻³")
    print(f"  Flat-band (pH 8.1): {SEMI.V_fb:.2f} V vs RHE")
    print(f"  D_n (Einstein):     {SEMI.D_n_calc():.2e} m²/s")
    print(f"  D_p (Einstein):     {SEMI.D_p_calc():.2e} m²/s")
    print(f"  L_n (diff. length): {SEMI.L_n()*1e9:.0f} nm")
    print(f"  L_p (diff. length): {SEMI.L_p()*1e9:.0f} nm")
    print(f"  n_i:                {SEMI.n_i_base:.1e} m⁻³")
    print("\n--- Electrolyte: Seawater ---")
    print(f"  pH:                 {ELEC.pH}")
    print(f"  Conductivity:       {ELEC.conductivity} S/m")
    print(f"  [Cl⁻]:             {ELEC.c_Cl} mol/m³")
    print(f"  [OH⁻]:             {ELEC.c_OH:.2e} mol/m³")
    print("\n--- Reactions ---")
    print(f"  OER: E⁰ = {OER.E0} V vs RHE  (j₀ = {OER.j0:.1e} A/m²)")
    print(f"  HER: E⁰ = {HER.E0} V vs RHE  (j₀ = {HER.j0:.1e} A/m²)")
    print(f"  CER: E⁰ = {CER.E0} V vs RHE  (j₀ = {CER.j0:.1e} A/m²)")
    print("\n--- Reactor ---")
    print(
        f"  Channel:            {GEOM.length*100:.1f} cm × {GEOM.height*1000:.1f} mm × {GEOM.width*100:.1f} cm"
    )
    print(f"  Electrode area:     {GEOM.electrode_area*1e4:.1f} cm²")
    print("\n--- Scale-Up Target ---")
    print(
        f"  H₂ target:          {SCALE.H2_target_kg_day:.0f} kg/day ({SCALE.H2_target_kg_day/1000:.0f} tonnes/day)"
    )
    print("=" * 60)


if __name__ == "__main__":
    print_config_summary()
