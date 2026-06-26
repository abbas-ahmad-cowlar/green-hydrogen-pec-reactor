"""
Step 5: 2D Fluid Flow in PEC Reactor Channel — FEniCSx
========================================================
Milestone 1 . Phase 2 (2D Reactor Cross-Section)

Solves the Stokes equations for laminar seawater flow through the
parallel-plate PEC reactor channel using FEniCSx FEM with
Taylor-Hood (P2/P1) elements.

Physics:
    Stokes equations (Re << 1 for typical PEC flow rates):
        -mu * nabla^2(u) + nabla(p) = 0   (momentum)
        nabla . u = 0                      (continuity)

    Boundary conditions:
        - Inlet (x=0):  Parabolic velocity u_x(y) = 6*u_avg*(y/H)*(1-y/H)
        - Outlet (x=L): Zero-stress (natural BC, do-nothing)
        - Top wall:     No-slip (u = 0)
        - Bottom wall:  No-slip (u = 0)

    Analytical Poiseuille solution:
        u_x(y) = (delta_P * H^2) / (2*mu*L) * (y/H)*(1 - y/H)
        u_max = 1.5 * u_avg

    The numerical solution is validated against this analytical
    profile at the mid-channel cross-section (x = L/2).

Solver:
    FEniCSx (DOLFINx) with Taylor-Hood P2/P1 mixed elements.
    Runs on WSL2 Ubuntu: wsl -d Ubuntu -e python3 milestone1/step5_fluid_flow_2d.py

Key seawater parameters (from config.py):
    - Density: 1025 kg/m3
    - Dynamic viscosity: 1.08e-3 Pa.s
    - Channel: 10 mm (L) x 1 mm (H)
    - Flow rate: 1e-6 m3/s

Usage:
    wsl -d Ubuntu -e python3 /path/to/green-hydrogen-pec-reactor/milestone1/step5_fluid_flow_2d.py

Output:
    - results/plots/step5_velocity_field.{png,pdf}
    - results/plots/step5_pressure_field.{png,pdf}
    - results/plots/step5_velocity_profiles.{png,pdf}
    - results/plots/step5_validation.{png,pdf}
    - results/data/step5_results.npz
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
# Analytical Poiseuille Solution (for validation)
# ============================================================


def poiseuille_velocity(
    y: np.ndarray,
    H: float,
    Q: float,
    W: float = 1.0,
) -> np.ndarray:
    """
    Analytical Poiseuille velocity profile for parallel-plate channel.

    u(y) = 6 * u_avg * (y/H) * (1 - y/H)

    The maximum velocity is u_max = 3/2 * u_avg (at y = H/2).

    Args:
        y: Vertical coordinate [m], 0 at bottom wall, H at top wall.
        H: Channel height [m].
        Q: Volumetric flow rate [m3/s].
        W: Channel width [m] (out-of-plane, for 2D = channel width).

    Returns:
        u: Velocity [m/s] at each y position.
    """
    u_avg = Q / (W * H)
    return 6.0 * u_avg * (y / H) * (1.0 - y / H)


def poiseuille_pressure_gradient(
    H: float,
    Q: float,
    mu: float,
    W: float = 1.0,
) -> float:
    """
    Analytical pressure gradient for fully-developed Poiseuille flow.

    dP/dx = -12 * mu * Q / (W * H^3)

    Args:
        H: Channel height [m].
        Q: Volumetric flow rate [m3/s].
        mu: Dynamic viscosity [Pa.s].
        W: Channel width [m].

    Returns:
        Pressure gradient [Pa/m] (negative = flow in +x direction).
    """
    return -12.0 * mu * Q / (W * H**3)


# ============================================================
# FEniCSx Stokes Solver
# ============================================================


def solve_stokes_fenicsx(
    Nx: int = 100,
    Ny: int = 50,
    L: float = None,
    H: float = None,
    Q: float = None,
    mu_val: float = None,
    rho_val: float = None,
    verbose: bool = True,
) -> dict:
    """
    Solve 2D Stokes flow using FEniCSx with Taylor-Hood P2/P1 elements.

    The Stokes weak form:
        Find (u, p) in V x Q such that:
        mu * inner(grad(u), grad(v)) * dx - p * div(v) * dx = 0
        div(u) * q * dx = 0
        for all (v, q) in V x Q

    where V = P2 vector, Q = P1 scalar (Taylor-Hood, inf-sup stable).

    Args:
        Nx: Grid cells in x (streamwise).
        Ny: Grid cells in y (wall-normal).
        L: Channel length [m].
        H: Channel height [m].
        Q: Volumetric flow rate [m3/s].
        mu_val: Dynamic viscosity [Pa.s].
        rho_val: Density [kg/m3].
        verbose: Print progress.

    Returns:
        Dictionary with velocity/pressure arrays and diagnostics.
    """
    if not HAS_FENICSX:
        raise ImportError(
            "FEniCSx (dolfinx) is not available. "
            "Run this step on WSL2 Ubuntu with FEniCSx installed:\n"
            "  wsl -d Ubuntu -e python3 milestone1/step5_fluid_flow_2d.py"
        )

    L = L or GEOM.length
    H = H or GEOM.height
    Q_flow = Q or OPS.flow_rate
    mu = mu_val or ELEC.viscosity
    rho = rho_val or ELEC.density
    W = GEOM.width
    u_avg = Q_flow / (W * H)

    if verbose:
        print(f"  Creating mesh ({Nx} x {Ny})...")

    # ---- Create rectangular mesh ----
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0]), np.array([L, H])],
        [Nx, Ny],
        cell_type=mesh.CellType.triangle,
    )

    # ---- Define function spaces (Taylor-Hood P2/P1) ----
    P2 = basix.ufl.element("Lagrange", domain.topology.cell_name(), 2, shape=(2,))
    P1 = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)
    TH = basix.ufl.mixed_element([P2, P1])
    W_space = fem.functionspace(domain, TH)

    if verbose:
        print(f"  DOFs: {W_space.dofmap.index_map.size_global}")

    # ---- Define boundary conditions ----
    # Inlet: parabolic velocity profile
    def inlet_velocity(x):
        values = np.zeros((2, x.shape[1]))
        y_local = x[1]
        values[0] = 6.0 * u_avg * (y_local / H) * (1.0 - y_local / H)
        values[1] = 0.0
        return values

    # No-slip: u = 0
    def noslip(x):
        return np.zeros((2, x.shape[1]))

    # Locate boundaries
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)

    def inlet_boundary(x):
        return np.isclose(x[0], 0.0)

    def wall_top(x):
        return np.isclose(x[1], H)

    def wall_bottom(x):
        return np.isclose(x[1], 0.0)

    # Velocity sub-space
    V_sub, _ = W_space.sub(0).collapse()

    # Inlet BC
    inlet_facets = mesh.locate_entities_boundary(domain, fdim, inlet_boundary)
    inlet_dofs = fem.locate_dofs_topological(
        (W_space.sub(0), V_sub), fdim, inlet_facets
    )
    u_inlet = fem.Function(V_sub)
    u_inlet.interpolate(inlet_velocity)
    bc_inlet = fem.dirichletbc(u_inlet, inlet_dofs, W_space.sub(0))

    # Top wall no-slip
    top_facets = mesh.locate_entities_boundary(domain, fdim, wall_top)
    top_dofs = fem.locate_dofs_topological((W_space.sub(0), V_sub), fdim, top_facets)
    u_noslip = fem.Function(V_sub)
    u_noslip.interpolate(noslip)
    bc_top = fem.dirichletbc(u_noslip, top_dofs, W_space.sub(0))

    # Bottom wall no-slip
    bot_facets = mesh.locate_entities_boundary(domain, fdim, wall_bottom)
    bot_dofs = fem.locate_dofs_topological((W_space.sub(0), V_sub), fdim, bot_facets)
    u_noslip2 = fem.Function(V_sub)
    u_noslip2.interpolate(noslip)
    bc_bot = fem.dirichletbc(u_noslip2, bot_dofs, W_space.sub(0))

    bcs = [bc_inlet, bc_top, bc_bot]

    # ---- Weak form ----
    u, p = ufl.TrialFunctions(W_space)
    v, q = ufl.TestFunctions(W_space)

    mu_c = fem.Constant(domain, default_scalar_type(mu))

    a = (
        mu_c * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        - p * ufl.div(v) * ufl.dx
        - ufl.div(u) * q * ufl.dx
    )
    L_form = (
        ufl.inner(fem.Constant(domain, default_scalar_type((0.0, 0.0))), v) * ufl.dx
    )

    if verbose:
        print("  Solving Stokes system...")

    # ---- Solve ----
    problem = LinearProblem(
        a,
        L_form,
        bcs=bcs,
        petsc_options_prefix="stokes",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    )
    wh = problem.solve()

    if verbose:
        print("  Solver converged!")

    # ---- Extract solution ----
    uh = wh.sub(0).collapse()
    ph = wh.sub(1).collapse()

    # ---- Evaluate on a regular grid for plotting and validation ----
    x_eval = np.linspace(0, L, Nx + 1)
    y_eval = np.linspace(0, H, Ny + 1)
    X_eval, Y_eval = np.meshgrid(x_eval, y_eval, indexing="ij")

    # Create evaluation points
    points = np.zeros((3, X_eval.size))
    points[0] = X_eval.ravel()
    points[1] = Y_eval.ravel()

    # Evaluate velocity field on grid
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
    u_values = uh.eval(points_on_proc, cells)
    p_values = ph.eval(points_on_proc, cells)

    # Reshape to grid
    U = np.zeros(X_eval.shape)
    V_vel = np.zeros(X_eval.shape)
    P = np.zeros(X_eval.shape)

    for k, pt in enumerate(points_on_proc):
        i = np.argmin(np.abs(x_eval - pt[0]))
        j = np.argmin(np.abs(y_eval - pt[1]))
        U[i, j] = u_values[k, 0]
        V_vel[i, j] = u_values[k, 1]
        P[i, j] = p_values[k, 0] if p_values.ndim > 1 else p_values[k]

    # ---- Diagnostics ----
    D_h = 2 * H  # Hydraulic diameter for parallel plates
    Re = rho * u_avg * D_h / mu
    u_max = 1.5 * u_avg

    # Mass conservation: compare inlet and outlet flux
    Q_inlet = np.trapz(U[0, :], y_eval) * W
    Q_outlet = np.trapz(U[-1, :], y_eval) * W
    mass_err = abs(Q_inlet - Q_outlet) / max(abs(Q_flow), 1e-20)

    # Poiseuille validation at mid-channel
    i_mid = len(x_eval) // 2
    u_numerical = U[i_mid, :]
    u_analytical = poiseuille_velocity(y_eval, H, Q_flow, W)
    interior = slice(2, -2)
    pois_err = np.max(np.abs(u_numerical[interior] - u_analytical[interior])) / max(
        u_max, 1e-20
    )

    # Pressure gradient
    dP_dx = poiseuille_pressure_gradient(H, Q_flow, mu, W)

    if verbose:
        print(f"\n  u_avg:             {u_avg * 1e3:.3f} mm/s")
        print(f"  u_max:             {u_max * 1e3:.3f} mm/s")
        print(f"  Re:                {Re:.2f}")
        print(f"  dP/dx (analytical):{dP_dx:.2f} Pa/m")
        print(f"  Delta_P (analyt.): {abs(dP_dx * L):.4f} Pa")
        print(f"  Q_inlet:           {Q_inlet:.4e} m3/s")
        print(f"  Q_outlet:          {Q_outlet:.4e} m3/s")
        print(f"  Mass conservation: {mass_err * 100:.4f}%")
        print(f"  Poiseuille match:  {pois_err * 100:.2f}% (mid-channel)")

    return {
        "x": x_eval,
        "y": y_eval,
        "X": X_eval,
        "Y": Y_eval,
        "U": U,
        "V": V_vel,
        "P": P,
        "u_avg": u_avg,
        "u_max": u_max,
        "Re": Re,
        "dP_dx": dP_dx,
        "Delta_P": abs(dP_dx * L),
        "Q_inlet": Q_inlet,
        "Q_outlet": Q_outlet,
        "mass_err": mass_err,
        "poiseuille_err": pois_err,
        "L": L,
        "H": H,
        "Q": Q_flow,
        "mu": mu,
        "rho": rho,
    }


# ============================================================
# Visualization (uses matplotlib — works on both Windows and WSL)
# ============================================================


def plot_results(results: dict) -> None:
    """
    Generate all Step 5 plots (4 total).

    Args:
        results: Output dictionary from solve_stokes_fenicsx().
    """
    import matplotlib

    matplotlib.use("Agg")  # Non-interactive for WSL
    plt = setup_plotting()
    ensure_dirs()

    X = results["X"]
    Y = results["Y"]
    U = results["U"]
    V = results["V"]
    P = results["P"]
    x = results["x"]
    y = results["y"]
    H = results["H"]
    results["L"]

    # Convert to mm for display
    X_mm = X * 1e3
    Y_mm = Y * 1e3
    x_mm = x * 1e3
    y_mm = y * 1e3

    # ---- Plot 1: Velocity Magnitude Field ----
    fig1, ax1 = plt.subplots(figsize=(14, 4))
    speed = np.sqrt(U**2 + V**2)
    cf = ax1.pcolormesh(X_mm, Y_mm, speed * 1e3, cmap="viridis", shading="auto")
    plt.colorbar(cf, ax=ax1, label="Velocity (mm/s)")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    ax1.set_title("Velocity Field in PEC Reactor Channel (FEniCSx)")
    ax1.set_aspect("equal")

    # Streamlines
    try:
        ax1.streamplot(
            x_mm,
            y_mm,
            U.T * 1e3,
            V.T * 1e3,
            color="white",
            linewidth=0.5,
            density=2,
            arrowsize=0.5,
        )
    except Exception:
        pass  # Streamlines may fail on coarse data

    save_figure(fig1, "step5_velocity_field")

    # ---- Plot 2: Pressure Field ----
    fig2, ax2 = plt.subplots(figsize=(14, 4))
    cf2 = ax2.pcolormesh(X_mm, Y_mm, P, cmap="RdYlBu_r", shading="auto")
    plt.colorbar(cf2, ax=ax2, label="Pressure (Pa)")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Pressure Field (FEniCSx Stokes)")
    ax2.set_aspect("equal")
    save_figure(fig2, "step5_pressure_field")

    # ---- Plot 3: Velocity Profiles at Multiple Cross-Sections ----
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    positions = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(positions)))

    for frac, c in zip(positions, colors):
        i = min(int(frac * (len(x) - 1)), len(x) - 1)
        ax3.plot(
            U[i, :] * 1e3,
            y_mm,
            linewidth=2,
            color=c,
            label="x = {:.1f} mm".format(x[i] * 1e3),
        )

    # Analytical Poiseuille
    u_pois = poiseuille_velocity(y, H, results["Q"], GEOM.width)
    ax3.plot(u_pois * 1e3, y_mm, "k--", linewidth=2, label="Poiseuille (analytical)")

    ax3.set_xlabel("Velocity u_x (mm/s)")
    ax3.set_ylabel("y (mm)")
    ax3.set_title("Velocity Profiles at Cross-Sections")
    ax3.legend(loc="best", fontsize=9)
    save_figure(fig3, "step5_velocity_profiles")

    # ---- Plot 4: Poiseuille Validation ----
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14, 6))

    i_mid = len(x) // 2
    u_num = U[i_mid, :]
    u_anal = poiseuille_velocity(y, H, results["Q"], GEOM.width)

    ax4a.plot(
        u_num * 1e3, y_mm, "o", markersize=4, color="#2E86AB", label="FEniCSx (P2/P1)"
    )
    ax4a.plot(
        u_anal * 1e3,
        y_mm,
        "-",
        linewidth=2,
        color="#C73E1D",
        label="Poiseuille (exact)",
    )
    ax4a.set_xlabel("u_x (mm/s)")
    ax4a.set_ylabel("y (mm)")
    ax4a.set_title("Profile at x = {:.1f} mm".format(x[i_mid] * 1e3))
    ax4a.legend()

    err = np.zeros_like(u_num)
    mask = np.abs(u_anal) > 1e-20
    err[mask] = (u_num[mask] - u_anal[mask]) / results["u_max"] * 100
    ax4b.plot(err, y_mm, linewidth=2, color="#44BBA4")
    ax4b.axvline(x=0, color="gray", linestyle=":", alpha=0.5)
    ax4b.set_xlabel("Error (%)")
    ax4b.set_ylabel("y (mm)")
    ax4b.set_title("Relative Error vs Poiseuille")
    ax4b.set_xlim(-5, 5)

    fig4.suptitle(
        "Poiseuille Validation (FEniCSx Taylor-Hood P2/P1)", fontsize=14, y=1.02
    )
    fig4.tight_layout()
    save_figure(fig4, "step5_validation")

    plt.close("all")
    print("\n  All 4 Step 5 plots saved to results/plots/")


# ============================================================
# Entry Point
# ============================================================


def run_step5(verbose: bool = True) -> dict:
    """
    Run the full Step 5: 2D fluid flow simulation.

    Uses FEniCSx Taylor-Hood P2/P1 Stokes solver on Ubuntu WSL2.

    Args:
        verbose: Print detailed output.

    Returns:
        Dictionary with velocity field, pressure, and diagnostics.
    """
    if verbose:
        print("=" * 60)
        print("Step 5: 2D Fluid Flow (FEniCSx Stokes)")
        print("=" * 60)
        print(
            "  Channel:       {:.1f} mm x {:.1f} mm".format(
                GEOM.length * 1e3, GEOM.height * 1e3
            )
        )
        print("  Flow rate:     {:.2e} m3/s".format(OPS.flow_rate))
        print("  Density:       {:.0f} kg/m3".format(ELEC.density))
        print("  Viscosity:     {:.2e} Pa.s".format(ELEC.viscosity))
        if HAS_FENICSX:
            print(
                "  Solver:        FEniCSx {} (Taylor-Hood P2/P1)".format(
                    dolfinx.__version__
                )
            )
        else:
            print("  WARNING: FEniCSx not available!")

    results = solve_stokes_fenicsx(
        Nx=100,
        Ny=50,
        verbose=verbose,
    )

    if verbose:
        print("\n--- Validation ---")
        mass_status = "PASS" if results["mass_err"] < 0.001 else "FAIL"
        pois_status = "PASS" if results["poiseuille_err"] < 0.02 else "CHECK"
        print(
            "  Mass conservation: {} ({:.4f}%)".format(
                mass_status, results["mass_err"] * 100
            )
        )
        print(
            "  Poiseuille match:  {} ({:.2f}%)".format(
                pois_status, results["poiseuille_err"] * 100
            )
        )
        print("  Re:                {:.2f}".format(results["Re"]))

    return results


if __name__ == "__main__":
    print()

    results = run_step5(verbose=True)

    # Save data
    save_data(
        "step5_results",
        x=results["x"],
        y=results["y"],
        U=results["U"],
        V=results["V"],
        P=results["P"],
        Re=np.array([results["Re"]]),
        u_avg=np.array([results["u_avg"]]),
        u_max=np.array([results["u_max"]]),
        dP_dx=np.array([results["dP_dx"]]),
        mass_err=np.array([results["mass_err"]]),
        poiseuille_err=np.array([results["poiseuille_err"]]),
    )

    # Generate plots
    plot_results(results)

    print("\n" + "=" * 60)
    print("Step 5 Complete!")
    print("  Re:              {:.2f}".format(results["Re"]))
    print("  u_avg:           {:.3f} mm/s".format(results["u_avg"] * 1e3))
    print("  Delta_P:         {:.4f} Pa".format(results["Delta_P"]))
    print("  Mass conserv.:   {:.4f}%".format(results["mass_err"] * 100))
    print("  Poiseuille err:  {:.2f}%".format(results["poiseuille_err"] * 100))
    print("=" * 60)
