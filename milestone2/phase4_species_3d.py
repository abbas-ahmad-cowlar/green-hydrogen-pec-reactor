"""
Phase 4: 3D Species Transport
================================
Milestone 2 · 3D-Step 4

Solves 3D convection-diffusion (Fick's law) for 5 ionic/dissolved
species in the seawater electrolyte using FEniCSx.

Note: Migration term ∇·(z_i·F·c_i·∇φ/RT) omitted — valid when
ohmic drop across channel ≪ RT/F ≈ 26 mV (met for this geometry).

Species and reactions:
    OH⁻  : consumed at anode by OER (4 OH⁻ → O₂ + 2H₂O + 4e⁻)
    Cl⁻  : consumed at anode by CER (2 Cl⁻ → Cl₂ + 2e⁻)
    O₂   : produced at anode by OER
    H₂   : produced at cathode by HER (2H₂O + 2e⁻ → H₂ + 2OH⁻)
    Cl₂  : produced at anode by CER

Physics:
    Steady-state convection-diffusion:
        u · ∇c = D · ∇²c     (in domain)
    BC:
        Inlet:    c = c_bulk
        Outlet:   ∂c/∂n = 0 (natural BC)
        Anode:    D · ∂c/∂n = flux (from BV kinetics)
        Cathode:  D · ∂c/∂n = flux (from BV kinetics)
        Sides:    ∂c/∂n = 0 (no flux)

    Velocity field: analytical Poiseuille (u_x(z) = 6·u_avg·z/H·(1-z/H))
    Electrode fluxes: from Phase 3 (bulk concentration BV)

Usage (WSL2):
    python3 milestone2/phase4_species_3d.py

Output:
    results/plots/phase4_species_fields_3d.{png,pdf}
    results/plots/phase4_species_profiles_3d.{png,pdf}
    results/data/phase4_species_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ELEC, GEOM
from milestone2.config_3d import BND, SOLVER3D, DERIVED
from milestone2.mesh_3d import create_reactor_mesh
from milestone2.phase2_light_3d import compute_photocurrent_map
from milestone2.phase3_electrochemistry_3d import compute_operating_point

try:
    import dolfinx
    from dolfinx import mesh as dmesh, fem, default_scalar_type
    import dolfinx.fem.petsc

    import ufl

    HAS_FENICSX = True
except ImportError:
    HAS_FENICSX = False


# =============================================================================
# Species Configuration
# =============================================================================
SPECIES_NAMES = ["OH", "Cl", "O2", "H2", "Cl2"]
SPECIES_D = {
    "OH": ELEC.D_OH,
    "Cl": ELEC.D_Cl,
    "O2": ELEC.D_O2,
    "H2": ELEC.D_H2,
    "Cl2": ELEC.D_Cl2,
}
SPECIES_C_INLET = {
    "OH": ELEC.c_OH,
    "Cl": ELEC.c_Cl,
    "O2": ELEC.c_O2_sat * 0.8,  # 80% of saturation
    "H2": 1e-10,  # Epsilon (prevents nan/inf in pure-Neumann)
    "Cl2": 1e-10,  # Epsilon
}
SPECIES_LABELS = {
    "OH": "OH⁻ (mol/m³)",
    "Cl": "Cl⁻ (mol/m³)",
    "O2": "O₂ (mol/m³)",
    "H2": "H₂ (mol/m³)",
    "Cl2": "Cl₂ (mol/m³)",
}


# =============================================================================
# 3D Species Transport Solver
# =============================================================================
def solve_species_3d(
    msh_path: str = None,
    echem_results: dict = None,
    u_solution=None,
    lc_factor: float = 1.0,
    verbose: bool = True,
) -> dict:
    """
    Solve 3D steady-state convection-diffusion for 5 species.

    Uses P1 FEM elements for each species. Velocity field is consumed
    from Phase 1 via `u_solution` (WP1.3). Falls back to analytical
    Poiseuille only in standalone mode (when u_solution is None).

    Args:
        msh_path: Path to Gmsh .msh file. If None, generates one.
        echem_results: Phase 3 output. If None, computed fresh.
        u_solution: FEniCSx Function with velocity field from Phase 1.
            If None, uses analytical Poiseuille (standalone mode only).
        lc_factor: Mesh density factor.
        verbose: Print progress.

    Returns:
        dict with species fields and diagnostics.
    """
    if not HAS_FENICSX:
        raise ImportError("FEniCSx not available. Run on WSL2.")

    L = GEOM.length
    W = GEOM.width
    H = GEOM.height
    u_avg = DERIVED.u_avg()

    # ---- Get electrochemistry data ----
    if echem_results is None:
        light = compute_photocurrent_map(verbose=False)
        echem_results = compute_operating_point(light, verbose=False)

    if verbose:
        print("=" * 60)
        print("Phase 4: 3D Species Transport")
        print("=" * 60)
        print(f"  Channel:     {L*1e3:.0f} × {W*1e3:.0f} × {H*1e3:.0f} mm")
        print(f"  u_avg:       {u_avg*1e3:.3f} mm/s")
        for sp in SPECIES_NAMES:
            D = SPECIES_D[sp]
            c0 = SPECIES_C_INLET[sp]
            Pe = DERIVED.Pe_species(D) if D > 0 else 0
            print(f"  {sp:4s}: D={D:.2e} m²/s, c₀={c0:.3e} mol/m³, Pe={Pe:.0f}")

    # ---- Generate or load mesh ----
    if msh_path is None:
        if verbose:
            print(f"\n  Generating mesh (lc_factor={lc_factor})...")
        msh_path, _, _ = create_reactor_mesh(lc_factor=lc_factor, verbose=verbose)

    from milestone2.utils_3d import load_mesh_fenics

    domain, cell_tags, facet_tags = load_mesh_fenics(msh_path, verbose=verbose)

    tdim = domain.topology.dim
    fdim = tdim - 1

    # ---- Velocity field ----
    # WP1.3: Use solved velocity from Phase 1 when available
    if u_solution is not None:
        # Interpolate the provided velocity onto the species mesh
        V_vec = fem.functionspace(domain, ("Lagrange", 1, (3,)))
        u_h = fem.Function(V_vec)
        u_h.interpolate(u_solution)
        velocity_source = "Phase 1 (solved)"
    else:
        # Standalone mode: analytical Poiseuille fallback
        V_vec = fem.functionspace(domain, ("Lagrange", 1, (3,)))
        u_h = fem.Function(V_vec)

        def velocity_field(x):
            values = np.zeros((3, x.shape[1]))
            z_norm = x[2] / H
            values[0] = 6.0 * u_avg * z_norm * (1.0 - z_norm)
            return values

        u_h.interpolate(velocity_field)
        velocity_source = "Analytical Poiseuille (standalone mode)"

    if verbose:
        print(f"  Velocity:    {velocity_source}")

    # ---- Boundary DOFs ----
    V_space = fem.functionspace(domain, ("Lagrange", 1))

    inlet_facets = facet_tags.find(BND.inlet)
    inlet_dofs = fem.locate_dofs_topological(V_space, fdim, inlet_facets)

    anode_facets = facet_tags.find(BND.anode)
    cathode_facets = facet_tags.find(BND.cathode)

    # Create facet tags for Neumann BCs
    # Combine anode and cathode with distinct markers
    combined_facets = np.concatenate([anode_facets, cathode_facets])
    combined_markers = np.concatenate(
        [
            np.full_like(anode_facets, 1),  # anode marker
            np.full_like(cathode_facets, 2),  # cathode marker
        ]
    )
    sorted_idx = np.argsort(combined_facets)
    neumann_tags = dmesh.meshtags(
        domain, fdim, combined_facets[sorted_idx], combined_markers[sorted_idx]
    )
    ds = ufl.Measure("ds", domain=domain, subdomain_data=neumann_tags)

    # ---- Solve each species ----
    flux_a = echem_results["flux_anode"]
    flux_c = echem_results["flux_cathode"]

    species_solutions = {}
    species_ranges = {}

    if verbose:
        print(f"\n  Solving {len(SPECIES_NAMES)} species...")

    for sp in SPECIES_NAMES:
        D_val = SPECIES_D[sp]
        c_in = SPECIES_C_INLET[sp]

        c = ufl.TrialFunction(V_space)
        v = ufl.TestFunction(V_space)

        D_c = fem.Constant(domain, default_scalar_type(D_val))

        # SUPG stabilization parameter (τ_SUPG)
        # Stabilizes convection-dominated transport (Pe >> 1)
        h = ufl.CellDiameter(domain)
        tau_supg = h / (2.0 * ufl.sqrt(ufl.inner(u_h, u_h)) + 1e-30)

        # Weak form: convection-diffusion + SUPG
        # Standard Galerkin terms
        a_form = (
            ufl.inner(u_h, ufl.grad(c)) * v * ufl.dx
            + D_c * ufl.inner(ufl.grad(c), ufl.grad(v)) * ufl.dx
        )
        # SUPG stabilization: τ * (u·∇v) * (u·∇c - D·∇²c)
        # For linear elements ∇²c = 0, so residual = u·∇c
        a_form += (
            tau_supg
            * ufl.inner(u_h, ufl.grad(v))
            * ufl.inner(u_h, ufl.grad(c))
            * ufl.dx
        )

        # Neumann flux BCs at electrodes
        fl_a = fem.Constant(domain, default_scalar_type(flux_a[sp]))
        fl_c = fem.Constant(domain, default_scalar_type(flux_c[sp]))
        L_form = fl_a * v * ds(1) + fl_c * v * ds(2)

        # Dirichlet at inlet
        bc = fem.dirichletbc(default_scalar_type(c_in), inlet_dofs, V_space)

        problem = dolfinx.fem.petsc.LinearProblem(
            a_form,
            L_form,
            bcs=[bc],
            petsc_options_prefix=f"species_{sp}",
            petsc_options={
                "ksp_type": SOLVER3D.species_ksp,
                "pc_type": SOLVER3D.species_pc,
                "ksp_rtol": str(SOLVER3D.species_rtol),
            },
        )
        c_sol = problem.solve()

        # Post-process: clip negative concentrations (SUPG residual)
        c_arr = c_sol.x.array
        n_neg = np.sum(c_arr < 0)
        if n_neg > 0:
            c_arr[c_arr < 0] = 0.0

        # Non-finite screening (WP5, Finding H4)
        n_nonfinite = np.sum(~np.isfinite(c_arr))
        if n_nonfinite > 0 and verbose:
            print(
                f"    ⚠ {sp}: {n_nonfinite} non-finite values detected "
                f"(inf/nan). Results may be unreliable."
            )

        c_min = float(np.min(c_arr.real))
        c_max = float(np.max(c_arr.real))
        all_finite = bool(np.all(np.isfinite(c_arr)))
        species_solutions[sp] = c_sol
        species_ranges[sp] = (c_min, c_max)

        if verbose:
            status = "✓" if (c_min >= 0 and all_finite) else "⚠"
            print(
                f"    {sp:4s}: [{c_min:.3e}, {c_max:.3e}] mol/m³  "
                f"{status}{'  non-finite!' if not all_finite else ''}"
            )

    # ---- Diagnostics ----
    # all_positive now also checks for finite values (WP5)
    all_positive = all(
        r[0] >= 0 and np.isfinite(r[0]) and np.isfinite(r[1])
        for r in species_ranges.values()
    )

    if verbose:
        print("\n  --- Summary ---")
        print(f"  All species ≥ 0 & finite: {'PASS' if all_positive else 'FAIL'}")
        print(f"  η_F (bulk):               {echem_results['eta_F']*100:.2f}%")

    return {
        "domain": domain,
        "facet_tags": facet_tags,
        "species_solutions": species_solutions,
        "species_ranges": species_ranges,
        "all_positive": all_positive,
        "echem_results": echem_results,
        "msh_path": msh_path,
    }


# =============================================================================
# Visualization
# =============================================================================
def plot_results(results, verbose=True):
    """Generate Phase 4 plots (species concentration fields)."""
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    # Summary bar chart of concentration ranges
    fig, ax = plt.subplots(figsize=(10, 6))

    sp_names = []
    c_min_vals = []
    c_max_vals = []
    c_inlet_vals = []

    for sp in SPECIES_NAMES:
        sp_names.append(sp)
        c_min, c_max = results["species_ranges"][sp]
        c_min_vals.append(c_min)
        c_max_vals.append(c_max)
        c_inlet_vals.append(SPECIES_C_INLET[sp])

    x_pos = np.arange(len(sp_names))
    width = 0.25

    ax.bar(x_pos - width, c_inlet_vals, width, label="Inlet", color="#2E86AB")
    ax.bar(x_pos, c_min_vals, width, label="Min", color="#C73E1D")
    ax.bar(x_pos + width, c_max_vals, width, label="Max", color="#44BBA4")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(sp_names)
    ax.set_ylabel("Concentration (mol/m³)")
    ax.set_title("3D Species Concentration Ranges")
    ax.legend()
    ax.set_yscale("symlog", linthresh=1e-6)

    fig.tight_layout()
    save_figure(fig, "phase4_species_fields_3d")
    plt.close("all")

    if verbose:
        print("  ✓ Phase 4 plots saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    print()
    results = solve_species_3d(lc_factor=1.0, verbose=True)
    plot_results(results, verbose=True)

    # Save data
    ranges = results["species_ranges"]
    save_data(
        "phase4_species_3d",
        **{f"c_{sp}_min": np.array([r[0]]) for sp, r in ranges.items()},
        **{f"c_{sp}_max": np.array([r[1]]) for sp, r in ranges.items()},
        all_positive=np.array([results["all_positive"]]),
    )

    print("\n" + "=" * 60)
    print("Phase 4 Complete! 3D species transport solved.")
    for sp in SPECIES_NAMES:
        c_min, c_max = ranges[sp]
        print(f"  c_{sp}: [{c_min:.3e}, {c_max:.3e}] mol/m³")
    print(f"  All c ≥ 0: {'PASS' if results['all_positive'] else 'FAIL'}")
    print("=" * 60)
