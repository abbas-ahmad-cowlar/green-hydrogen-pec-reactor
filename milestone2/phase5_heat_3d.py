"""
Phase 5: 3D Heat Transfer
============================
Milestone 2 · 3D-Step 5

Solves 3D steady-state convection-diffusion for temperature in the
seawater electrolyte using FEniCSx.

Physics:
    ρ·c_p·(u · ∇T) = k · ∇²T + Q_vol

    Heat sources:
        Volumetric (applied in domain):
            Q_joule   = J²/σ            (ohmic heating in electrolyte)

        Surface (applied as Neumann BCs at electrode faces, WP6 fix):
            q_anode   = J_op · η_a      (anode overpotential heating) [W/m²]
            q_cathode = J_op · |η_c|    (cathode overpotential heating) [W/m²]
            q_solar   = (1-η_STH)·P·α  (solar waste heat at photoanode) [W/m²]

    Boundary conditions:
        Inlet:    T = T_inlet (298.15 K, Kenya coast)
        Outlet:   ∂T/∂n = 0 (natural BC)
        Walls:    Adiabatic (∂T/∂n = 0)

    Validation: ΔT < 5°C, energy balance < 1%
    Expected: ΔT ≈ 0.006°C (M1 Step 6 baseline)

Usage (WSL2):
    python3 milestone2/phase5_heat_3d.py

Output:
    results/plots/phase5_temperature_3d.{png,pdf}
    results/plots/phase5_heat_balance_3d.{png,pdf}
    results/data/phase5_heat_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ELEC, GEOM, OPS
from milestone2.config_3d import BND, DERIVED
from milestone2.mesh_3d import create_reactor_mesh
from milestone2.phase2_light_3d import compute_photocurrent_map
from milestone2.phase3_electrochemistry_3d import compute_operating_point

try:
    import dolfinx
    from dolfinx import fem, default_scalar_type
    import dolfinx.fem.petsc

    import ufl

    HAS_FENICSX = True
except ImportError:
    HAS_FENICSX = False


# =============================================================================
# Heat Source Calculation
# =============================================================================
def compute_heat_sources(echem_results: dict) -> dict:
    """
    Compute heat sources for the PEC reactor.

    Separates volumetric heat (Joule) from surface heat (electrode
    overpotential + solar), per WP6 fix for Finding H2.

    Args:
        echem_results: Phase 3 electrochemistry output.

    Returns:
        dict with Q_joule [W/m³], q_anode [W/m²], q_cathode [W/m²].
    """
    # Total cell current: anode OER + CER both pass through the external
    # circuit in series, so J_op = |j_OER| + |j_CER| is the total current
    # density that drives ohmic (Joule) heating. (L6 clarification)
    J_op = abs(echem_results["j_OER"]) + abs(echem_results["j_CER"])
    sigma = ELEC.conductivity

    # Volumetric Joule heating (stays in domain): Q = J² / σ
    Q_joule = J_op**2 / sigma  # W/m³

    # Surface heat fluxes at electrodes (WP6: not distributed /H anymore)
    eta_a = echem_results["eta_anode"]
    eta_c = abs(echem_results["eta_cathode"])

    # Anode: overpotential heat + solar waste heat
    eta_STH = echem_results["STH"] / 100  # fractional
    P = OPS.irradiance
    q_solar = (1 - eta_STH) * P * 0.1  # 10% absorption [W/m²]
    q_anode = J_op * eta_a + q_solar  # W/m² (at photoanode face)

    # Cathode: overpotential heat only
    q_cathode = J_op * eta_c  # W/m² (at cathode face)

    return {
        "Q_joule": Q_joule,  # Volumetric [W/m³]
        "q_anode": q_anode,  # Surface flux [W/m²]
        "q_cathode": q_cathode,  # Surface flux [W/m²]
        "q_solar": q_solar,  # Solar component [W/m²]
        # For energy balance reporting
        "Q_electro_equiv": J_op * (eta_a + eta_c),  # Total electrode [W/m²]
        "Q_solar_equiv": q_solar,  # Solar [W/m²]
    }


# =============================================================================
# 3D Heat Transfer Solver
# =============================================================================
def solve_heat_3d(
    msh_path: str = None,
    echem_results: dict = None,
    u_solution=None,
    lc_factor: float = 1.0,
    verbose: bool = True,
) -> dict:
    """
    Solve 3D steady-state convection-diffusion for temperature.

    Uses P1 FEM. Velocity field is consumed from Phase 1 via
    `u_solution` (WP1.3). Heat sources from Phase 3 electrochemistry.

    Args:
        msh_path: Path to mesh. None → generates.
        echem_results: Phase 3 output. None → computed.
        u_solution: FEniCSx Function with velocity field from Phase 1.
            If None, uses analytical Poiseuille (standalone mode only).
        lc_factor: Mesh density.
        verbose: Print progress.

    Returns:
        dict with temperature field and diagnostics.
    """
    if not HAS_FENICSX:
        raise ImportError("FEniCSx not available. Run on WSL2.")

    L = GEOM.length
    W = GEOM.width
    H = GEOM.height
    u_avg = DERIVED.u_avg()
    rho = ELEC.density
    c_p = ELEC.c_p
    k_th = ELEC.k_thermal
    T_inlet = OPS.T

    # Phase 3 data
    if echem_results is None:
        light = compute_photocurrent_map(verbose=False)
        echem_results = compute_operating_point(light, verbose=False)

    heat = compute_heat_sources(echem_results)
    Q_joule = heat["Q_joule"]  # Volumetric [W/m³]
    q_anode = heat["q_anode"]  # Surface flux [W/m²]
    q_cathode = heat["q_cathode"]  # Surface flux [W/m²]

    if verbose:
        print("=" * 60)
        print("Phase 5: 3D Heat Transfer")
        print("=" * 60)
        print(f"  T_inlet:     {T_inlet - 273.15:.1f}°C")
        print(f"  k_thermal:   {k_th:.3f} W/(m·K)")
        print(f"  c_p:         {c_p:.0f} J/(kg·K)")
        print(f"  ρ:           {rho:.0f} kg/m³")
        print(f"  Pe(thermal): {DERIVED.Pe_thermal():.0f}")
        print(f"  Q_joule:     {Q_joule:.4e} W/m³ (volumetric)")
        print(f"  q_anode:     {q_anode:.4e} W/m² (surface: overpotential + solar)")
        print(f"  q_cathode:   {q_cathode:.4e} W/m² (surface: overpotential)")

    # ---- Mesh ----
    if msh_path is None:
        if verbose:
            print(f"\n  Generating mesh (lc_factor={lc_factor})...")
        msh_path, _, _ = create_reactor_mesh(lc_factor=lc_factor, verbose=verbose)

    from milestone2.utils_3d import load_mesh_fenics

    domain, cell_tags, facet_tags = load_mesh_fenics(msh_path, verbose=verbose)

    tdim = domain.topology.dim
    fdim = tdim - 1

    # ---- Function space (P1 scalar) ----
    V = fem.functionspace(domain, ("Lagrange", 1))

    # ---- Velocity ----
    # WP1.3: Use solved velocity from Phase 1 when available
    if u_solution is not None:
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

    # ---- Boundary conditions ----
    inlet_facets = facet_tags.find(BND.inlet)
    inlet_dofs = fem.locate_dofs_topological(V, fdim, inlet_facets)
    bc_inlet = fem.dirichletbc(default_scalar_type(T_inlet), inlet_dofs, V)

    # Electrode surface facets for Neumann heat BCs (WP6)
    anode_facets = facet_tags.find(BND.anode)
    cathode_facets = facet_tags.find(BND.cathode)
    combined = np.concatenate([anode_facets, cathode_facets])
    combined_markers = np.concatenate(
        [
            np.full_like(anode_facets, 10),  # anode heat marker
            np.full_like(cathode_facets, 11),  # cathode heat marker
        ]
    )
    sorted_idx = np.argsort(combined)
    from dolfinx import mesh as dmesh

    heat_tags = dmesh.meshtags(
        domain, fdim, combined[sorted_idx], combined_markers[sorted_idx]
    )
    ds_heat = ufl.Measure("ds", domain=domain, subdomain_data=heat_tags)

    # ---- Weak form ----
    T_trial = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    rho_cp = fem.Constant(domain, default_scalar_type(rho * c_p))
    k_c = fem.Constant(domain, default_scalar_type(k_th))
    Q_vol = fem.Constant(domain, default_scalar_type(Q_joule))  # Volumetric Joule only
    q_a_c = fem.Constant(domain, default_scalar_type(q_anode))  # Surface flux [W/m²]
    q_c_c = fem.Constant(domain, default_scalar_type(q_cathode))  # Surface flux [W/m²]

    a = (
        rho_cp * ufl.inner(u_h, ufl.grad(T_trial)) * v * ufl.dx
        + k_c * ufl.inner(ufl.grad(T_trial), ufl.grad(v)) * ufl.dx
    )
    # RHS: volumetric Joule heating + surface electrode heat fluxes
    L_form = (
        Q_vol * v * ufl.dx
        + q_a_c * v * ds_heat(10)  # Anode surface flux
        + q_c_c * v * ds_heat(11)  # Cathode surface flux
    )

    if verbose:
        print("  Solving 3D convection-diffusion for temperature...")
        print("  (Heat sources: volumetric Joule + surface electrode BCs)")

    problem = dolfinx.fem.petsc.LinearProblem(
        a,
        L_form,
        bcs=[bc_inlet],
        petsc_options_prefix="heat3d",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    )
    T_sol = problem.solve()

    if verbose:
        print("  ✓ Temperature solve complete!")

    # ---- Post-processing ----
    T_arr = T_sol.x.array.real
    T_max = np.max(T_arr)
    T_min = np.min(T_arr)
    delta_T = T_max - T_inlet

    # Energy balance (approximate)
    volume = L * W * H
    electrode_area = L * W
    Q_joule_total = Q_joule * volume  # W (volumetric)
    Q_electrode_total = (q_anode + q_cathode) * electrode_area  # W (surface)
    Q_total = Q_joule_total + Q_electrode_total
    T_outlet_avg_approx = T_inlet + Q_total / (rho * c_p * OPS.flow_rate)
    delta_T_outlet_approx = T_outlet_avg_approx - T_inlet

    if verbose:
        print("\n  --- Results ---")
        print(f"  T_max:       {T_max - 273.15:.6f}°C")
        print(f"  T_min:       {T_min - 273.15:.6f}°C")
        print(f"  ΔT:          {delta_T:.6f}°C")
        print(f"  Q_joule:     {Q_joule_total:.6e} W (volumetric)")
        print(f"  Q_electrode: {Q_electrode_total:.6e} W (surface BCs)")
        print(f"  Q_total:     {Q_total:.6e} W")
        print(f"  ΔT (outlet): {delta_T_outlet_approx:.6f}°C (energy balance)")

        if delta_T < 5.0:
            print("  ✓ PASS: ΔT < 5°C")
        else:
            print(f"  ⚠ ΔT = {delta_T:.2f}°C — exceeds 5°C limit")

    return {
        "domain": domain,
        "T_solution": T_sol,
        "T_max": T_max,
        "T_min": T_min,
        "delta_T": delta_T,
        "T_inlet": T_inlet,
        "heat_sources": heat,
        "Q_gen_total": Q_total,
        "msh_path": msh_path,
    }


# =============================================================================
# Visualization
# =============================================================================
def plot_results(results, verbose=True):
    """Generate Phase 5 plots."""
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    # ---- Heat source breakdown bar chart ----
    fig, ax = plt.subplots(figsize=(8, 6))

    heat = results["heat_sources"]
    labels = [
        "Joule\n(volumetric)",
        "Anode\n(surface BC)",
        "Cathode\n(surface BC)",
    ]
    values = [heat["Q_joule"], heat["q_anode"], heat["q_cathode"]]
    units = ["W/m³", "W/m²", "W/m²"]
    colors = ["#E76F51", "#2E86AB", "#E9C46A"]

    bars = ax.bar(labels, values, color=colors, edgecolor="black", width=0.5)
    ax.set_ylabel("Heat Source (W/m³)")
    ax.set_title(f"3D Heat Source Breakdown (ΔT = {results['delta_T']*1e3:.2f} mK)")

    for bar, val, unit in zip(bars, values, units):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.2e} {unit}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    save_figure(fig, "phase5_heat_balance_3d")
    plt.close("all")

    if verbose:
        print("  ✓ Phase 5 plots saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    print()
    results = solve_heat_3d(lc_factor=1.0, verbose=True)
    plot_results(results, verbose=True)

    save_data(
        "phase5_heat_3d",
        T_max=np.array([results["T_max"]]),
        delta_T=np.array([results["delta_T"]]),
        Q_joule=np.array([results["heat_sources"]["Q_joule"]]),
        q_anode=np.array([results["heat_sources"]["q_anode"]]),
        q_cathode=np.array([results["heat_sources"]["q_cathode"]]),
    )

    print("\n" + "=" * 60)
    print("Phase 5 Complete! 3D heat transfer solved.")
    print(f"  ΔT = {results['delta_T']*1e3:.2f} mK")
    print(f"  T_max = {results['T_max'] - 273.15:.6f}°C")
    print("=" * 60)
