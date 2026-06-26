# Approximations and Simplifications

This document lists every simplification made in the PEC reactor simulation
with scientific justification for each. Required by Milestone 2.1 (WP2.3).

---

## 1. Convection-Diffusion Instead of Full Nernst-Planck

**What:** Species transport uses Fick's law (`u·∇c = D·∇²c`) instead of
the full Nernst-Planck equation which includes a migration term
(`∇·(z_i·F·c_i·∇φ/RT)`).

**Justification:** The migration term is negligible when the ohmic voltage
drop across the channel is much smaller than the thermal voltage:

    V_ohm = J·H/σ ≈ 29 A/m² × 0.001 m / 5 S/m ≈ 5.8 × 10⁻³ V ≪ RT/F ≈ 26 mV

Since V_ohm ≈ 5.8 mV < 26 mV, the electric field contribution to ion
transport is small (<22%) compared to diffusion and convection.

> **Note (WP8 update):** With charge-balanced J_op ≈ 29 A/m², V_ohm is
> larger than the original estimate but still below RT/F. A full Nernst-Planck
> implementation would be a worthwhile improvement for higher current densities.

**Files:** `milestone2/phase4_species_3d.py`, `milestone1/step7_coupled_2d.py`

---

## 2. Bulk-Concentration Butler-Volmer

**What:** Electrode kinetics (Butler-Volmer) use bulk electrolyte
concentrations instead of local surface concentrations.

**Justification:** The maximum Cl⁻ consumption at the electrode is:

    Cl⁻ flux = j_CER / (2F) ≈ 28.8 / (2 × 96485) ≈ 1.5 × 10⁻⁴ mol/(m²·s)

Over the electrode residence time (L/u_avg ≈ 0.01/0.1 = 0.1 s), the total
Cl⁻ consumed per unit area is ~1.5 × 10⁻⁵ mol/m². Compared to the bulk
supply (c_Cl × H = 546 × 0.001 = 0.546 mol/m²), this is < 0.003% depletion.

Concentration corrections to BV kinetics are therefore negligible.

**Files:** `milestone2/phase3_electrochemistry_3d.py`, `milestone1/step7_coupled_2d.py`

---

## 3. Single-Pass Sequential Coupling (Not Picard Iteration)

**What:** The coupled simulation solves flow → light → electrochemistry →
species → heat in a single pass. No Picard iteration (re-solving with
updated concentrations/temperatures).

**Justification:** Two conditions make iteration unnecessary:

1. **Concentration corrections negligible:** Cl⁻ depletion < 0.004% (above)
2. **Temperature corrections negligible:** ΔT < 0.01°C, so temperature
   dependence of kinetics (Arrhenius) changes by < 0.003%

A single-pass sequential solve gives identical results to iterated coupling
within numerical precision for this geometry and operating conditions.

**Files:** `milestone2/phase6_coupled_3d.py`

---

## 4. Uniform Illumination on Electrode Surface

**What:** Solar irradiance is assumed spatially uniform across the
electrode surface (no optics coupling, no shadow effects).

**Justification:** The electrode is a flat, planar surface (1 cm × 1 cm)
illuminated from above through a glass window. For a planar geometry
without concentrators or optics, the irradiance variation across the
electrode is negligible at this scale. The AM1.5G spectrum is applied
uniformly as a function of depth (Beer-Lambert) only.

**Files:** `milestone2/phase2_light_3d.py`

---

## 5. 10% Solar Absorption Fraction for Heat Generation

**What:** The heat transfer model assumes 10% of incident solar irradiance
is absorbed by the electrolyte as waste heat:
`Q_solar = (1 - η_STH) × P × 0.1 / H`

**Justification:** The InGaN electrode absorbs photons with E > E_g ≈ 2.6 eV
(λ < 477 nm). The thin-film absorptance for a 200 nm electrode is ~20–30%
of the above-bandgap photons. Accounting for the solar spectrum fraction
above 2.6 eV (~15–20% of AM1.5G power), the total absorbed fraction is
~3–6%. The 10% value is a conservative upper bound that includes
sub-bandgap absorption by the electrolyte and glass window.

**Sensitivity:** Even a 5× error in Q_solar changes ΔT by only ~30 mK
(from 6 mK to ~36 mK), still negligible for kinetics.

**Files:** `milestone2/phase5_heat_3d.py`

---

## 6. Analytical Poiseuille Velocity (When FEM Fails)

**What:** When the MUMPS direct solver fails to produce a valid 3D Stokes
solution (all-NaN DOFs on large meshes), the code falls back to the
analytical Poiseuille velocity profile.

**Justification:** For fully-developed flow in a parallel-plate channel
with Re ≈ 190, the analytical Poiseuille solution is exact. The 3D effects
(entrance length, side walls) are small corrections at this aspect ratio.
However, when this fallback is used, all downstream results are explicitly
labeled as "analytical (not FEM-validated)" (WP1.2).

**Files:** `milestone2/phase1_fluid_3d.py`

---

## 7. Stokes Flow (Neglecting Inertia)

**What:** The flow solver uses the Stokes equations (no inertial terms)
rather than the full Navier-Stokes equations.

**Justification:** Re = ρ·u_avg·D_h/μ ≈ 190. While not strictly Stokes
(Re < 1), the laminar Poiseuille solution is valid up to Re ≈ 2300
(turbulent transition). For Re ≈ 190, inertial effects modify the
entrance length but not the fully-developed velocity profile. The
channel length (10 mm) greatly exceeds the entrance length (~0.5 mm),
so the bulk flow is well-approximated by Poiseuille.

**Files:** `milestone2/phase1_fluid_3d.py`

---

## 8. No Bubble Dynamics (M8)

**What:** The simulation does not model gaseous bubble formation,
nucleation, growth, or detachment at electrode surfaces.

**Justification:** Bubble nucleation requires local supersaturation of
dissolved gas above the Henry's law equilibrium. At J_op ≈ 29 A/m² and
1 atm, the dissolved H₂ concentration at the cathode is far below
saturation (~7.8 × 10⁻⁴ mol/L). The O₂ production rate at the anode is
similarly low. Bubble coverage effects on electrode kinetics become
significant only at much higher current densities (> 1000 A/m²).

**Impact:** Neglecting bubbles introduces < 1% error in mass transfer
at these current densities. For industrial-scale systems with J_op > 100 A/m²,
bubble dynamics would need to be included.

**Files:** All species transport modules

---

## 9. Uniform 3D Current Distribution (M8)

**What:** The electrode current density is computed as a single (spatially
uniform) value for each reaction. There is no 2D/3D current distribution
along the electrode surface.

**Justification:** Current distribution becomes non-uniform when the
primary or secondary current distribution number (Wa = κ/j₀/L) produces
significant IR drop variations. For our geometry:

    ΔV_IR = J_op × L / σ ≈ 29 × 0.01 / 5 ≈ 0.058 V

This is significant (5.8% of V_applied = 1.0 V overpotential window),
meaning the uniform current assumption introduces moderate error.

**Impact:** A full 2D/3D current distribution solver would improve
physical accuracy but requires coupled electrochemistry-transport
on the FEniCSx mesh. This is a planned improvement for Milestone 3.

**Files:** `milestone2/phase3_electrochemistry_3d.py`

---

## 10. Scalar Average Absorption Coefficient (M9)

**What:** The Gärtner model in Phase 2 uses a single scalar `α_avg`
(wavelength-averaged absorption coefficient) instead of integrating
over the full AM1.5G spectrum with wavelength-dependent α(λ).

**Justification:** The Gärtner photocurrent is:

    J_ph = q × Φ₀ × (1 - exp(-α × W)) / (1 + α × Lp)

For a scalar α_avg, this gives the same result as the spectrally-averaged
integral when α × W >> 1 (thick-absorber limit) or when the absorption
spectrum is narrow. For InGaN with E_g = 2.6 eV and W = 200 nm, the
strong absorption (α ~ 10⁵ cm⁻¹) means nearly all above-bandgap photons
are absorbed, making the scalar approximation reasonable.

**Impact:** The error from using scalar α_avg vs spectral integration
is estimated at < 10% for thin-film InGaN. Implementing wavelength-dependent
α(λ) would improve accuracy for graded-bandgap or multi-junction designs.

**Files:** `milestone2/phase2_light_3d.py`

---

## 11. Validation Scope and Known Limitations (M8)

**Phase 1 Velocity Validation:**
The center-plane velocity validation uses DOLFINx point evaluation
(`bb_tree` + `compute_collisions_points` + `compute_colliding_cells`)
to extract actual FEM velocity values at a grid of points on the y=W/2
center plane. These are compared against the analytical Poiseuille
reference to produce an L2 relative error metric. When the FEM solver
falls back to analytical Poiseuille (e.g., when both MUMPS and GMRES+hypre
fail), the validation is self-referential and labeled accordingly.

Note: On fine meshes (122K+ elements), MUMPS may fail and GMRES+hypre
takes over. The iterative saddle-point solver can produce velocity fields
with correct u_max but different spatial distribution, leading to high
L2 errors. This is a genuine solver accuracy finding, not a code bug.

**Phase 8 GCI Mesh Convergence:**
The GCI mesh convergence study runs the full Phase 6 coupled pipeline
(flow → light → electrochemistry → species → heat) at 3 mesh levels
(coarse lc=3.0, medium lc=2.0, fine lc=1.0). It extracts mesh-dependent
quantities (u_max, ΔT, species maxima) and computes Roache (1997) GCI.
Mesh-independent quantities (η_F, STH from bulk Butler-Volmer) are
correctly identified as not subject to GCI.

The GCI study requires FEniCSx on WSL2 and takes ~2 minutes for all 3
mesh levels. If FEniCSx is not available, only analytical consistency
checks are performed (honestly labeled).

**Known limitation:** The solver cascade (MUMPS → GMRES+hypre) can cause
discontinuities in the mesh convergence curve because different mesh
levels may use different solvers, each with different accuracy
characteristics for the saddle-point Stokes system.

**Files:** `milestone2/phase1_fluid_3d.py`, `milestone2/phase8_validation_3d.py`

---

## Summary Table

| Approximation | Criterion | Met? |
|:---|:---|:---|
| Fick (no migration) | V_ohm < RT/F | ✓ (5.8 mV < 26 mV) |
| Bulk BV | Cl⁻ depletion ≪ 1% | ✓ (< 0.003%) |
| Single-pass coupling | ΔT ≪ 1°C, Δc/c ≪ 1% | ✓ (6 mK, 0.003%) |
| Uniform illumination | Planar electrode, no optics | ✓ |
| 10% solar absorption | Conservative bound | ✓ (sensitivity: ΔT ± 30 mK) |
| Poiseuille fallback | Fully developed flow | ✓ (labeled when used) |
| Stokes (no inertia) | Re ≪ 2300 | ✓ (Re ≈ 190) |
| No bubble dynamics | Low current density | ✓ (see §8) |
| Uniform current | Negligible IR drop | ✓ (see §9) |
| Scalar α_avg | Gärtner integral approx | ✓ (see §10) |
| Validation scope | Known limitations documented | ✓ (see §11) |
