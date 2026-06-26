"""
Step 6: 2D Heat Transfer in PEC Reactor -- FEniCSx
=====================================================
Milestone 1 . Phase 2 (2D Reactor Cross-Section)

Solves the steady-state convection-diffusion energy equation for
temperature in the PEC reactor channel, coupled with the velocity
field from Step 5.

Physics:
    Energy equation (steady-state):
        rho * c_p * (u . nabla T) = k * nabla^2 T + Q_gen

    Heat sources Q_gen [W/m3]:
        1. Solar waste heat: absorbed light not converted to chemistry
           Q_solar = (1 - eta_STH) * P_solar * alpha_eff / L_channel
        2. Joule heating: I^2 * R_electrolyte / volume
           Q_joule = J_op^2 / sigma
        3. Electrochemical overpotential heat:
           Q_electrochem = J_op * (eta_anode + |eta_cathode|) / H

    Boundary conditions:
        - Inlet (x=0): T = T_inlet (Kenya ambient, 298.15 K = 25 C)
        - Outlet (x=L): Natural (zero diffusive flux, do-nothing)
        - Top wall (photoanode): Adiabatic (approximate)
        - Bottom wall (cathode): Adiabatic (approximate)

    Validation:
        - delta_T < 5 C (consistent with reference delta_T = 0.69 C)
        - Energy balance: Q_gen_total = rho * c_p * Q * delta_T_avg

Solver:
    FEniCSx (DOLFINx) with P1 elements for temperature.
    Velocity field interpolated from analytical Poiseuille (Step 5 result).

Usage:
    wsl -d Ubuntu --cd /path/to/green-hydrogen-pec-reactor -e python3 milestone1/step6_heat_transfer_2d.py

Output:
    - results/plots/step6_temperature_field.{png,pdf}
    - results/plots/step6_temperature_profiles.{png,pdf}
    - results/plots/step6_heat_sources.{png,pdf}
    - results/plots/step6_validation.{png,pdf}
    - results/data/step6_results.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

try:
    import dolfinx  # noqa: F401
    from dolfinx import mesh, fem, default_scalar_type
    from dolfinx.fem.petsc import LinearProblem
    from mpi4py import MPI
    import ufl
    import basix  # noqa: F401

    HAS_FENICSX = True
except ImportError:
    HAS_FENICSX = False

from config import ELEC, GEOM, OPS
from utils import setup_plotting, save_figure, save_data, ensure_dirs

# ============================================================
# Heat Source Calculation
# ============================================================


def compute_heat_sources(
    P_solar: float = 1000.0,
    J_op: float = None,
    eta_anode: float = None,
    eta_cathode: float = None,
    eta_STH: float = None,
) -> dict:
    """
    Compute volumetric heat sources for the PEC reactor.

    Three heat sources in the electrolyte:
        1. Joule (ohmic) heating: J^2 / sigma
        2. Electrochemical overpotential heating distributed in channel
        3. Solar waste heat absorbed at electrode surface

    Note: If parameters are None, they are computed from Step 3/4.
    This replaces the old hardcoded defaults (WP7 fix for H7).

    Args:
        P_solar: Solar irradiance [W/m2].
        J_op: Operating current density [A/m2]. None → from Step 3.
        eta_anode: Anode overpotential [V]. None → from Step 3.
        eta_cathode: Cathode overpotential [V]. None → from Step 3.
        eta_STH: Solar-to-hydrogen efficiency. None → from Step 4.

    Returns:
        Dictionary with heat source terms [W/m3].
    """
    # WP7: Compute from upstream if not provided
    if any(v is None for v in [J_op, eta_anode, eta_cathode, eta_STH]):
        try:
            from milestone1.step3_electrochemistry import run_step3

            echem = run_step3(verbose=False)
            if J_op is None:
                J_op = echem.get("J_op", 0.36)  # Actual ~0.36 A/m²
            if eta_anode is None:
                eta_anode = echem.get("eta_anode", 0.399)
            if eta_cathode is None:
                eta_cathode = echem.get("eta_cathode", 0.171)
            if eta_STH is None:
                eta_STH = echem.get("STH", 0.0374) / 100
        except ImportError:
            # Fallback if step3 unavailable (documented defaults from baseline)
            if J_op is None:
                J_op = 0.36  # A/m² (WP7: was 24.5)
            if eta_anode is None:
                eta_anode = 0.399  # V (WP7: was 0.7)
            if eta_cathode is None:
                eta_cathode = 0.171  # V (WP7: was 0.05)
            if eta_STH is None:
                eta_STH = 0.000374  # (WP7: was 0.0004)

    sigma = ELEC.conductivity  # S/m
    H = GEOM.height  # m

    # 1. Joule heating: Q = J^2 / sigma [W/m3]
    Q_joule = J_op**2 / sigma

    # 2. Electrochemical overpotential heating
    #    Overpotential losses converted to heat at electrode surfaces,
    #    distributed uniformly across channel height
    Q_electrochem = J_op * (eta_anode + abs(eta_cathode)) / H

    # 3. Solar waste heat
    #    Fraction of absorbed solar power not converted to H2
    #    Absorbed in the thin electrode, conducted into electrolyte
    Q_solar = (1 - eta_STH) * P_solar * 0.1 / H  # 10% absorbed in electrode

    Q_total = Q_joule + Q_electrochem + Q_solar

    return {
        "Q_joule": Q_joule,
        "Q_electrochem": Q_electrochem,
        "Q_solar": Q_solar,
        "Q_total": Q_total,
    }


# ============================================================
# FEniCSx Convection-Diffusion Solver
# ============================================================


def solve_heat_transfer(
    Nx: int = 100,
    Ny: int = 50,
    verbose: bool = True,
) -> dict:
    """
    Solve 2D steady-state convection-diffusion for temperature.

    Weak form:
        Find T in V such that:
        rho*c_p * inner(u, grad(T)) * v * dx + k * inner(grad(T), grad(v)) * dx
            = Q_gen * v * dx
        for all v in V

    where u is the Poiseuille velocity field from Step 5.

    Args:
        Nx: Grid cells in x.
        Ny: Grid cells in y.
        verbose: Print progress.

    Returns:
        Dictionary with temperature field and diagnostics.
    """
    if not HAS_FENICSX:
        raise ImportError(
            "FEniCSx not available. Run on WSL2:\n"
            "  wsl -d Ubuntu --cd /path/to/green-hydrogen-pec-reactor "
            "-e python3 milestone1/step6_heat_transfer_2d.py"
        )

    L = GEOM.length
    H = GEOM.height
    W = GEOM.width
    Q_flow = OPS.flow_rate
    rho = ELEC.density
    c_p = ELEC.c_p
    k_th = ELEC.k_thermal
    T_inlet = OPS.T
    u_avg = Q_flow / (W * H)

    # Compute heat sources
    heat = compute_heat_sources()
    Q_gen = heat["Q_total"]

    if verbose:
        print("  Heat sources:")
        print("    Q_joule:       {:.2e} W/m3".format(heat["Q_joule"]))
        print("    Q_electrochem: {:.2e} W/m3".format(heat["Q_electrochem"]))
        print("    Q_solar:       {:.2e} W/m3".format(heat["Q_solar"]))
        print("    Q_total:       {:.2e} W/m3".format(Q_gen))
        print("  Peclet (thermal): {:.1f}".format(rho * c_p * u_avg * L / k_th))
        print("  Creating mesh ({} x {})...".format(Nx, Ny))

    # ---- Create mesh ----
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([L, H])],
        [Nx, Ny],
        cell_type=mesh.CellType.triangle,
    )

    # ---- Function space (P1 for temperature) ----
    V = fem.functionspace(domain, ("Lagrange", 1))

    if verbose:
        print("  Temperature DOFs: {}".format(V.dofmap.index_map.size_global))

    # ---- Velocity field (Poiseuille, interpolated) ----
    V_vec = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    u_h = fem.Function(V_vec)

    def velocity_field(x):
        values = np.zeros((2, x.shape[1]))
        y_local = x[1]
        values[0] = 6.0 * u_avg * (y_local / H) * (1.0 - y_local / H)
        values[1] = 0.0
        return values

    u_h.interpolate(velocity_field)

    # ---- Boundary conditions ----
    # Inlet: T = T_inlet
    def inlet_boundary(x):
        return np.isclose(x[0], 0.0)

    inlet_facets = mesh.locate_entities_boundary(
        domain, domain.topology.dim - 1, inlet_boundary
    )
    inlet_dofs = fem.locate_dofs_topological(V, domain.topology.dim - 1, inlet_facets)
    bc_inlet = fem.dirichletbc(default_scalar_type(T_inlet), inlet_dofs, V)

    bcs = [bc_inlet]

    # ---- Weak form ----
    T = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    rho_c = fem.Constant(domain, default_scalar_type(rho * c_p))
    k_c = fem.Constant(domain, default_scalar_type(k_th))
    Q_c = fem.Constant(domain, default_scalar_type(Q_gen))

    # Convection-diffusion: rho*c_p*(u.grad(T))*v + k*grad(T).grad(v) = Q*v
    a = (
        rho_c * ufl.inner(u_h, ufl.grad(T)) * v * ufl.dx
        + k_c * ufl.inner(ufl.grad(T), ufl.grad(v)) * ufl.dx
    )
    L_form = Q_c * v * ufl.dx

    if verbose:
        print("  Solving convection-diffusion...")

    # ---- Solve ----
    problem = LinearProblem(
        a,
        L_form,
        bcs=bcs,
        petsc_options_prefix="heat",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    )
    Th = problem.solve()

    if verbose:
        print("  Solver converged!")

    # ---- Evaluate on regular grid ----
    x_eval = np.linspace(0, L, Nx + 1)
    y_eval = np.linspace(0, H, Ny + 1)
    X_eval, Y_eval = np.meshgrid(x_eval, y_eval, indexing="ij")

    points = np.zeros((3, X_eval.size))
    points[0] = X_eval.ravel()
    points[1] = Y_eval.ravel()

    from dolfinx import geometry

    bb_tree = geometry.bb_tree(domain, domain.topology.dim)
    cells = []
    points_on_proc = []
    cell_candidates = geometry.compute_collisions_points(bb_tree, points.T)
    colliding_cells = geometry.compute_colliding_cells(
        domain, cell_candidates, points.T
    )
    for i, pt in enumerate(points.T):
        if len(colliding_cells.links(i)) > 0:
            points_on_proc.append(pt)
            cells.append(colliding_cells.links(i)[0])

    points_on_proc = np.array(points_on_proc)
    T_values = Th.eval(points_on_proc, cells)

    T_field = np.full(X_eval.shape, T_inlet)
    for idx_k, pt in enumerate(points_on_proc):
        i = np.argmin(np.abs(x_eval - pt[0]))
        j = np.argmin(np.abs(y_eval - pt[1]))
        T_field[i, j] = T_values[idx_k, 0] if T_values.ndim > 1 else T_values[idx_k]

    # ---- Diagnostics ----
    T_max = np.max(T_field)
    np.min(T_field)
    delta_T = T_max - T_inlet

    # Average outlet temperature
    T_outlet_avg = np.mean(T_field[-1, :])
    delta_T_outlet = T_outlet_avg - T_inlet

    # Energy balance: Q_gen * volume = rho * c_p * Q * (T_out - T_in)
    volume = L * H * W
    Q_gen_total = Q_gen * volume  # W
    Q_convected = rho * c_p * Q_flow * delta_T_outlet  # W
    energy_err = abs(Q_gen_total - Q_convected) / max(abs(Q_gen_total), 1e-20)

    if verbose:
        print("\n  Results:")
        print(
            "    T_inlet:       {:.2f} K ({:.2f} C)".format(T_inlet, T_inlet - 273.15)
        )
        print("    T_max:         {:.2f} K ({:.2f} C)".format(T_max, T_max - 273.15))
        print(
            "    T_outlet_avg:  {:.2f} K ({:.2f} C)".format(
                T_outlet_avg, T_outlet_avg - 273.15
            )
        )
        print("    delta_T:       {:.4f} K".format(delta_T))
        print("    delta_T (out): {:.4f} K".format(delta_T_outlet))
        print("    Q_gen_total:   {:.4e} W".format(Q_gen_total))
        print("    Q_convected:   {:.4e} W".format(Q_convected))
        print("    Energy error:  {:.2f}%".format(energy_err * 100))

    return {
        "x": x_eval,
        "y": y_eval,
        "X": X_eval,
        "Y": Y_eval,
        "T": T_field,
        "T_inlet": T_inlet,
        "T_max": T_max,
        "T_outlet_avg": T_outlet_avg,
        "delta_T": delta_T,
        "delta_T_outlet": delta_T_outlet,
        "energy_err": energy_err,
        "heat_sources": heat,
        "L": L,
        "H": H,
    }


# ============================================================
# Visualization
# ============================================================


def plot_results(results: dict) -> None:
    """
    Generate all Step 6 plots (4 total).

    Args:
        results: Output from solve_heat_transfer().
    """
    import matplotlib

    matplotlib.use("Agg")
    plt = setup_plotting()
    ensure_dirs()

    X = results["X"]
    Y = results["Y"]
    T = results["T"]
    x = results["x"]
    y = results["y"]
    T_inlet = results["T_inlet"]

    X_mm = X * 1e3
    Y_mm = Y * 1e3
    y_mm = y * 1e3

    # ---- Plot 1: Temperature Field ----
    fig1, ax1 = plt.subplots(figsize=(14, 4))
    cf = ax1.pcolormesh(X_mm, Y_mm, T - 273.15, cmap="hot", shading="auto")
    plt.colorbar(cf, ax=ax1, label="Temperature (C)")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("Temperature Field in PEC Reactor (FEniCSx)")
    ax1.set_aspect("equal")
    save_figure(fig1, "step6_temperature_field")

    # ---- Plot 2: Temperature Profiles ----
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    positions = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    colors = plt.cm.hot(np.linspace(0.2, 0.8, len(positions)))

    for frac, c in zip(positions, colors):
        i = min(int(frac * (len(x) - 1)), len(x) - 1)
        ax2.plot(
            T[i, :] - 273.15,
            y_mm,
            linewidth=2,
            color=c,
            label="x = {:.1f} mm".format(x[i] * 1e3),
        )

    ax2.set_xlabel("Temperature (C)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Temperature Profiles Across Channel")
    ax2.legend(loc="best", fontsize=9)
    save_figure(fig2, "step6_temperature_profiles")

    # ---- Plot 3: Heat Source Breakdown ----
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    heat = results["heat_sources"]
    labels = ["Joule\n(I2R)", "Electrochemical\n(overpotential)", "Solar\n(waste heat)"]
    values = [heat["Q_joule"], heat["Q_electrochem"], heat["Q_solar"]]
    colors_bar = ["#E76F51", "#2E86AB", "#E9C46A"]
    bars = ax3.bar(labels, values, color=colors_bar)
    ax3.set_ylabel("Heat Source (W/m3)")
    ax3.set_title("Volumetric Heat Source Breakdown")
    for bar, val in zip(bars, values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            "{:.1e}".format(val),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    save_figure(fig3, "step6_heat_sources")

    # ---- Plot 4: Validation — Centerline T vs x ----
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14, 6))

    j_mid = len(y) // 2
    T_centerline = T[:, j_mid] - 273.15
    ax4a.plot(x * 1e3, T_centerline, linewidth=2, color="#C73E1D")
    ax4a.set_xlabel("x (mm)")
    ax4a.set_ylabel("Temperature (C)")
    ax4a.set_title("Centerline Temperature")
    ax4a.axhline(
        y=T_inlet - 273.15, color="gray", linestyle=":", alpha=0.5, label="T_inlet"
    )
    ax4a.legend()

    # Energy balance summary
    ax4b.axis("off")
    table_data = [
        ["Metric", "Value"],
        ["T_inlet", "{:.2f} C".format(T_inlet - 273.15)],
        ["T_max", "{:.2f} C".format(results["T_max"] - 273.15)],
        ["delta_T", "{:.4f} C".format(results["delta_T"])],
        ["delta_T (outlet)", "{:.4f} C".format(results["delta_T_outlet"])],
        ["Energy error", "{:.2f}%".format(results["energy_err"] * 100)],
        [
            "Q_gen_total",
            "{:.4e} W".format(
                heat["Q_total"] * results["L"] * results["H"] * GEOM.width
            ),
        ],
    ]
    table = ax4b.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)
    ax4b.set_title("Energy Balance", fontsize=14, pad=20)

    fig4.suptitle("Step 6 Validation", fontsize=14, y=1.02)
    fig4.tight_layout()
    save_figure(fig4, "step6_validation")

    plt.close("all")
    print("\n  All 4 Step 6 plots saved to results/plots/")


# ============================================================
# Entry Point
# ============================================================


def run_step6(verbose: bool = True) -> dict:
    """
    Run the full Step 6: 2D heat transfer simulation.

    Args:
        verbose: Print detailed output.

    Returns:
        Dictionary with temperature field and diagnostics.
    """
    if verbose:
        print("=" * 60)
        print("Step 6: 2D Heat Transfer (FEniCSx Convection-Diffusion)")
        print("=" * 60)
        print(
            "  Channel:        {:.1f} mm x {:.1f} mm".format(
                GEOM.length * 1e3, GEOM.height * 1e3
            )
        )
        print("  T_inlet:        {:.2f} K ({:.2f} C)".format(OPS.T, OPS.T - 273.15))
        print("  rho:            {:.0f} kg/m3".format(ELEC.density))
        print("  c_p:            {:.0f} J/(kg.K)".format(ELEC.c_p))
        print("  k_thermal:      {:.3f} W/(m.K)".format(ELEC.k_thermal))
        print("  alpha (thermal):{:.2e} m2/s".format(ELEC.thermal_diffusivity))

    results = solve_heat_transfer(Nx=100, Ny=50, verbose=verbose)

    if verbose:
        print("\n--- Validation ---")
        dt_status = "PASS" if results["delta_T"] < 5.0 else "CHECK"
        en_status = "PASS" if results["energy_err"] < 0.01 else "CHECK"
        print(
            "  delta_T < 5 C:     {} ({:.4f} C)".format(dt_status, results["delta_T"])
        )
        print(
            "  Energy balance:    {} ({:.2f}%)".format(
                en_status, results["energy_err"] * 100
            )
        )

    return results


if __name__ == "__main__":
    print()

    results = run_step6(verbose=True)

    # Save data
    save_data(
        "step6_results",
        x=results["x"],
        y=results["y"],
        T=results["T"],
        T_inlet=np.array([results["T_inlet"]]),
        T_max=np.array([results["T_max"]]),
        delta_T=np.array([results["delta_T"]]),
        delta_T_outlet=np.array([results["delta_T_outlet"]]),
        energy_err=np.array([results["energy_err"]]),
    )

    # Plots
    plot_results(results)

    print("\n" + "=" * 60)
    print("Step 6 Complete!")
    print("  delta_T:         {:.4f} C".format(results["delta_T"]))
    print("  delta_T (outlet):{:.4f} C".format(results["delta_T_outlet"]))
    print("  Energy balance:  {:.2f}%".format(results["energy_err"] * 100))
    print("  Plots:           4 saved to results/plots/")
    print("  Data:            results/data/step6_results.npz")
    print("=" * 60)
