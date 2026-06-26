"""
Dashboard Data Pre-Computation (Full FEniCSx)
================================================
Generates all data the Digital Twin Dashboard needs by running
ACTUAL FEniCSx simulations — not analytical shortcuts.

Pipeline:
  1. Run FEniCSx coupled 3D solver at multiple parameter points
  2. Export solved velocity fields as structured grids (JSON)
  3. Run analytical sweeps (voltage, irradiance, indium)
  4. Export 3D glTF meshes with velocity coloring

Run from project root (WSL2):
    python3 dashboard/precompute.py

Requires: FEniCSx environment (WSL2 Ubuntu).
"""

import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
from config import CONST, SEMI, ELEC, OER, HER, CER, GEOM, OPS


# ===================================================================
# Phase A: FEniCSx simulations for velocity field grids
# ===================================================================

def run_fenicsx_velocity_grid(V_applied=1.8, lc_factor=2.0, grid_res=20, verbose=True):
    """
    Run the full coupled 3D FEniCSx simulation and extract the velocity
    field onto a structured grid for particle advection.

    Returns:
        dict with:
          - grid_x, grid_y, grid_z: 1D arrays of grid coordinates
          - velocity_x, velocity_y, velocity_z: 3D velocity components
          - velocity_mag: 3D magnitude field
          - domain_info: mesh statistics
    """
    from dolfinx import fem
    from milestone2.phase6_coupled_3d import run_coupled_3d

    if verbose:
        print(f"    Running FEniCSx 3D coupled solve (V={V_applied:.2f}V, lc={lc_factor})...")

    t0 = time.time()
    results = run_coupled_3d(lc_factor=lc_factor, V_applied=V_applied, verbose=False)
    dt = time.time() - t0
    if verbose:
        print(f"    FEniCSx solve completed in {dt:.1f}s")

    flow = results["flow"]
    domain = flow["domain"]

    # Interpolate velocity to P1 for sampling
    V_p1 = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    u_p1 = fem.Function(V_p1)
    u_p1.interpolate(flow["u_solution"])

    # Get mesh bounds
    coords = domain.geometry.x
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0)

    # Create structured grid
    gx = np.linspace(float(x_min), float(x_max), grid_res)
    gy = np.linspace(float(y_min), float(y_max), grid_res)
    gz = np.linspace(float(z_min), float(z_max), max(5, grid_res // 4))

    if verbose:
        print(f"    Sampling velocity on {len(gx)}×{len(gy)}×{len(gz)} grid...")

    # Sample velocity at grid points using bounding box tree
    from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells

    tree = bb_tree(domain, domain.topology.dim)

    # Build all grid points
    points_list = []
    for iz, zval in enumerate(gz):
        for iy, yval in enumerate(gy):
            for ix, xval in enumerate(gx):
                points_list.append([xval, yval, zval])

    points = np.array(points_list, dtype=np.float64)

    # Find cells containing each point
    cell_candidates = compute_collisions_points(tree, points)

    # For each point, extract velocity
    nx, ny, nz = len(gx), len(gy), len(gz)
    vel_x = np.zeros((nz, ny, nx))
    vel_y = np.zeros((nz, ny, nx))
    vel_z = np.zeros((nz, ny, nx))

    cells_found = 0
    for idx in range(len(points)):
        iz = idx // (ny * nx)
        iy = (idx % (ny * nx)) // nx
        ix = idx % nx

        candidates = cell_candidates.links(idx)
        if len(candidates) > 0:
            cell = candidates[0]
            try:
                val = u_p1.eval(points[idx], [cell])
                vel_x[iz, iy, ix] = float(val[0])
                vel_y[iz, iy, ix] = float(val[1])
                vel_z[iz, iy, ix] = float(val[2])
                cells_found += 1
            except Exception:
                pass

    vel_mag = np.sqrt(vel_x**2 + vel_y**2 + vel_z**2)

    if verbose:
        print(f"    Sampled {cells_found}/{len(points)} points "
              f"(u_max={vel_mag.max()*1e3:.1f} mm/s)")

    num_cells = domain.topology.index_map(domain.topology.dim).size_local

    return {
        "grid_x": gx.tolist(),
        "grid_y": gy.tolist(),
        "grid_z": gz.tolist(),
        "velocity_x": vel_x.tolist(),
        "velocity_y": vel_y.tolist(),
        "velocity_z": vel_z.tolist(),
        "velocity_mag": vel_mag.tolist(),
        "u_max_ms": float(vel_mag.max()),
        "domain_bounds": {
            "x_min": float(x_min), "x_max": float(x_max),
            "y_min": float(y_min), "y_max": float(y_max),
            "z_min": float(z_min), "z_max": float(z_max),
        },
        "num_cells": num_cells,
    }


def run_fenicsx_parameter_sweep(verbose=True):
    """
    Run multiple FEniCSx simulations at key parameter points.
    Exports velocity grid at each point for dashboard interpolation.
    """
    # Key voltages where the J-V curve transitions
    voltages = [1.2, 1.4, 1.6, 1.8, 2.0, 2.5]

    if verbose:
        print(f"  FEniCSx parameter sweep ({len(voltages)} voltage points)...")

    sweep = {}
    for i, V in enumerate(voltages):
        if verbose:
            print(f"\n  [{i+1}/{len(voltages)}] V = {V:.2f}V")
        grid = run_fenicsx_velocity_grid(V_applied=V, grid_res=15, verbose=verbose)
        sweep[f"V_{V:.2f}"] = {
            "voltage": V,
            "u_max_ms": grid["u_max_ms"],
            "grid_x": grid["grid_x"],
            "grid_y": grid["grid_y"],
            "grid_z": grid["grid_z"],
            "velocity_mag": grid["velocity_mag"],
        }

    return sweep


# ===================================================================
# Phase B: Analytical parametric sweeps (fast, 200+ points each)
# ===================================================================

def precompute_voltage_sweep(verbose=True):
    """200-point voltage sweep using analytical electrochemistry."""
    from milestone2.phase2_light_3d import compute_photocurrent_map
    from milestone2.phase3_electrochemistry_3d import compute_operating_point

    if verbose:
        print("  Voltage sweep (200 points, 0.8–2.5V)...")

    voltages = np.linspace(0.8, 2.5, 200)
    light = compute_photocurrent_map(verbose=False)

    data = {"voltages": [], "STH": [], "eta_F": [], "J_op": [],
            "J_ph": float(light["J_ph"] / 10.0),
            "J_OER": [], "J_CER": [], "J_HER": []}

    for V in voltages:
        op = compute_operating_point(light, V_applied=V, verbose=False)
        data["voltages"].append(round(float(V), 4))
        data["STH"].append(round(float(op["STH"]), 6))
        data["eta_F"].append(round(float(op["eta_F"] * 100), 4))
        data["J_op"].append(round(float(op["J_op"] / 10.0), 4))
        data["J_OER"].append(round(float(op.get("J_OER", 0) / 10.0), 6))
        data["J_CER"].append(round(float(op.get("J_CER", 0) / 10.0), 6))
        data["J_HER"].append(round(float(op.get("J_HER", 0) / 10.0), 6))

    if verbose:
        idx_best = int(np.argmax(data["STH"]))
        print(f"    Peak STH: {data['STH'][idx_best]:.4f}% "
              f"at V={data['voltages'][idx_best]:.2f}V")

    return data


def precompute_irradiance_sweep(verbose=True):
    """20-point irradiance sweep."""
    from milestone2.phase2_light_3d import compute_photocurrent_map
    from milestone2.phase3_electrochemistry_3d import compute_operating_point

    if verbose:
        print("  Irradiance sweep (20 points, 1–100 suns)...")

    suns = np.concatenate([np.linspace(1, 10, 10), np.linspace(15, 100, 10)])
    data = {"suns": [], "P_solar": [], "STH": [], "J_ph": [], "J_op": []}

    for s in suns:
        P = float(s) * 1000.0
        light = compute_photocurrent_map(P_solar=P, verbose=False)
        op = compute_operating_point(light, verbose=False)
        data["suns"].append(round(float(s), 1))
        data["P_solar"].append(round(P, 0))
        data["STH"].append(round(float(op["STH"]), 6))
        data["J_ph"].append(round(float(light["J_ph"] / 10.0), 4))
        data["J_op"].append(round(float(op["J_op"] / 10.0), 4))

    if verbose:
        print(f"    1-sun STH: {data['STH'][0]:.4f}%")

    return data


def precompute_indium_sweep(verbose=True):
    """15-point indium fraction sweep."""
    from milestone2.phase2_light_3d import compute_photocurrent_map
    from milestone2.phase3_electrochemistry_3d import compute_operating_point

    if verbose:
        print("  Indium fraction sweep (15 points, x=0.05–0.40)...")

    x_values = np.linspace(0.05, 0.40, 15)
    data = {"x_indium": [], "bandgap_eV": [], "lambda_cutoff_nm": [],
            "STH": [], "J_ph": []}

    original_x = SEMI.x_indium
    for x in x_values:
        SEMI.x_indium = float(x)
        E_g = SEMI.effective_bandgap
        lam = CONST.h * CONST.c / (E_g * CONST.q) * 1e9

        try:
            light = compute_photocurrent_map(verbose=False)
            op = compute_operating_point(light, verbose=False)
            sth = float(op["STH"])
            jph = float(light["J_ph"] / 10.0)
        except Exception:
            sth = 0.0
            jph = 0.0

        data["x_indium"].append(round(float(x), 3))
        data["bandgap_eV"].append(round(float(E_g), 4))
        data["lambda_cutoff_nm"].append(round(float(lam), 1))
        data["STH"].append(round(sth, 6))
        data["J_ph"].append(round(jph, 4))

    SEMI.x_indium = original_x
    if verbose:
        print(f"    x=0.20 bandgap: {SEMI.effective_bandgap:.2f} eV")

    return data


def precompute_metadata():
    """Reactor configuration metadata."""
    E_g = SEMI.effective_bandgap
    lam = CONST.h * CONST.c / (E_g * CONST.q) * 1e9

    return {
        "material": "In₀.₂Ga₀.₈N",
        "electrolyte": "Seawater (pH 8.1)",
        "bandgap_eV": round(E_g, 3),
        "lambda_cutoff_nm": round(lam, 1),
        "channel_length_mm": round(GEOM.length * 1e3, 1),
        "channel_width_mm": round(GEOM.width * 1e3, 1),
        "channel_height_mm": round(GEOM.height * 1e3, 1),
        "electrode_area_cm2": round(GEOM.electrode_area * 1e4, 2),
        "flow_rate_mL_s": round(OPS.flow_rate * 1e6, 3),
        "temperature_K": OPS.T,
        "E0_OER_V": OER.E0,
        "E0_HER_V": HER.E0,
        "E0_CER_V": CER.E0,
        "x_indium": SEMI.x_indium,
        "Re": round(float(
            ELEC.density * (OPS.flow_rate / (GEOM.width * GEOM.height))
            * GEOM.height / ELEC.viscosity
        ), 1),
    }


# ===================================================================
# Phase C: 3D glTF mesh export (from FEniCSx solution)
# ===================================================================

def export_gltf_meshes(verbose=True):
    """Export 3 glTF meshes colored by FEniCSx-solved velocity field."""
    import pyvista as pv
    pv.OFF_SCREEN = True

    from dolfinx.plot import vtk_mesh
    from dolfinx import fem
    from milestone2.phase6_coupled_3d import run_coupled_3d

    if verbose:
        print("  Running FEniCSx 3D solve for mesh export...")

    results = run_coupled_3d(lc_factor=2.0, V_applied=1.8, verbose=False)
    flow = results["flow"]
    domain = flow["domain"]

    topology, cell_types, geometry = vtk_mesh(domain, domain.topology.dim)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    V_p1 = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    u_p1 = fem.Function(V_p1)
    u_p1.interpolate(flow["u_solution"])

    u_arr = u_p1.x.array.real
    n_dofs = V_p1.dofmap.index_map.size_local
    u_reshaped = u_arr[:n_dofs * 3].reshape(n_dofs, 3)
    u_mag = np.sqrt(np.sum(u_reshaped**2, axis=1))
    grid.point_data["velocity_mm_s"] = u_mag * 1e3

    H = GEOM.height
    W = GEOM.width
    num_cells = domain.topology.index_map(domain.topology.dim).size_local

    exports = [
        ("reactor_full.gltf", lambda g: g, "Full exterior"),
        ("reactor_yclip.gltf",
         lambda g: g.clip("y", origin=(0, W/2, 0)), "Y-clip"),
        ("reactor_zclip.gltf",
         lambda g: g.clip("z", origin=(0, 0, H * 0.5)), "Z-clip"),
    ]

    saved = []
    for fname, transform_fn, label in exports:
        path = DATA_DIR / fname
        mesh = transform_fn(grid)
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(mesh, scalars="velocity_mm_s", cmap="viridis",
                        show_edges=False)
        plotter.export_gltf(str(path))
        plotter.close()
        saved.append(str(path))
        if verbose:
            size_kb = path.stat().st_size / 1024
            print(f"    ✓ {fname} ({size_kb:.0f} KB) — {label}")

    return {"files": saved, "num_cells": num_cells}


# ===================================================================
# Main
# ===================================================================

def main():
    """Run all pre-computations."""
    print("=" * 60)
    print("Dashboard Pre-Computation (Full FEniCSx)")
    print("=" * 60)
    t0 = time.time()

    result = {}

    # 1. Metadata
    print("\n[1/6] Reactor metadata...")
    result["metadata"] = precompute_metadata()
    print("    ✓ Done")

    # 2. FEniCSx velocity field grids (the heavy lift)
    print("\n[2/6] FEniCSx velocity field grid (base case)...")
    result["velocity_field"] = run_fenicsx_velocity_grid(
        V_applied=1.8, grid_res=20, verbose=True)

    # 3. Voltage sweep (analytical — 200 points)
    print("\n[3/6] Voltage sweep (analytical)...")
    result["voltage_sweep"] = precompute_voltage_sweep()

    # 4. Irradiance sweep (analytical)
    print("\n[4/6] Irradiance sweep (analytical)...")
    result["irradiance_sweep"] = precompute_irradiance_sweep()

    # 5. Indium fraction sweep (analytical)
    print("\n[5/6] Indium fraction sweep (analytical)...")
    result["indium_sweep"] = precompute_indium_sweep()

    # Save JSON
    json_path = DATA_DIR / "reactor_data.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    size_kb = json_path.stat().st_size / 1024
    print(f"\n    ✓ Saved: reactor_data.json ({size_kb:.1f} KB)")

    # 6. glTF meshes (from FEniCSx)
    print("\n[6/6] 3D mesh export (FEniCSx)...")
    mesh_info = export_gltf_meshes()
    result["metadata"]["num_cells"] = mesh_info["num_cells"]

    # Re-save with mesh info
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Pre-computation complete in {elapsed:.1f}s")
    print(f"Output: {DATA_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
