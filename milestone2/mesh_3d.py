"""
3D Mesh Generation (Gmsh)
===========================
Milestone 2 · Phase 0 (Infrastructure)

Creates parametric 3D reactor geometry with Gmsh:
    - Rectangular channel: GEOM.length × GEOM.width × GEOM.height
    - Boundary markers: inlet(1), outlet(2), anode/top(3), cathode/bottom(4), sides(5)
    - Boundary layer mesh refinement near electrode surfaces
    - 3 resolution levels for mesh convergence study

Material: InGaN photoanode (top) / Pt cathode (bottom) / seawater electrolyte.
Geometry from config.py: 1 cm × 1 cm × 1 mm.

Usage (WSL2):
    python3 milestone2/mesh_3d.py

Output:
    results/meshes/reactor_3d.msh         (default medium)
    results/meshes/reactor_3d_coarse.msh  (convergence study)
    results/meshes/reactor_3d_medium.msh
    results/meshes/reactor_3d_fine.msh
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import os

from config import GEOM
from milestone2.config_3d import MESH3D, BND


# =============================================================================
# Mesh Generation
# =============================================================================
def create_reactor_mesh(
    lc_factor: float = 1.0,
    verbose: bool = True,
) -> tuple:
    """
    Create a 3D rectangular channel mesh using Gmsh.

    Generates a box geometry (L × W × H) with labelled physical groups
    for FEniCSx boundary condition application. Adaptive refinement
    near electrode surfaces resolves concentration boundary layers.

    Args:
        lc_factor: Mesh density multiplier (smaller = finer).
                   coarse=2.0, medium=1.0, fine=0.5.
        verbose: Print mesh statistics.

    Returns:
        tuple: (msh_path, num_nodes, num_elements)
    """
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1 if verbose else 0)
    gmsh.model.add("pec_reactor_3d")

    # Characteristic lengths (scaled by factor)
    lc = MESH3D.lc_bulk * lc_factor
    lc_fine = MESH3D.lc_electrode * lc_factor
    lc_inlet = MESH3D.lc_inlet * lc_factor

    L = GEOM.length
    W = GEOM.width
    H = GEOM.height

    if verbose:
        print(f"  Creating 3D mesh: {L*1e3:.0f} × {W*1e3:.0f} × {H*1e3:.0f} mm")
        print(
            f"  lc_factor={lc_factor}, lc={lc*1e3:.3f} mm, lc_fine={lc_fine*1e3:.3f} mm"
        )

    # ---- Create box geometry ----
    box = gmsh.model.occ.addBox(0, 0, 0, L, W, H)
    gmsh.model.occ.synchronize()

    # ---- Identify boundary surfaces by position ----
    surfaces = gmsh.model.getEntities(dim=2)

    inlet_surfs = []
    outlet_surfs = []
    bottom_surfs = []  # Cathode (z=0)
    top_surfs = []  # Photoanode (z=H)
    side_surfs = []  # y=0 and y=W

    tol = 1e-6  # Must exceed OCC BB padding (~1e-7)
    for dim, tag in surfaces:
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.occ.getBoundingBox(dim, tag)

        if abs(xmin) < tol and abs(xmax) < tol:
            inlet_surfs.append(tag)
        elif abs(xmin - L) < tol and abs(xmax - L) < tol:
            outlet_surfs.append(tag)
        elif abs(zmin) < tol and abs(zmax) < tol:
            bottom_surfs.append(tag)
        elif abs(zmin - H) < tol and abs(zmax - H) < tol:
            top_surfs.append(tag)
        else:
            side_surfs.append(tag)

    # ---- Physical groups (for FEniCSx boundary conditions) ----
    gmsh.model.addPhysicalGroup(2, inlet_surfs, tag=BND.inlet, name="inlet")
    gmsh.model.addPhysicalGroup(2, outlet_surfs, tag=BND.outlet, name="outlet")
    gmsh.model.addPhysicalGroup(2, top_surfs, tag=BND.anode, name="photoanode")
    gmsh.model.addPhysicalGroup(2, bottom_surfs, tag=BND.cathode, name="cathode")
    gmsh.model.addPhysicalGroup(2, side_surfs, tag=BND.side_walls, name="side_walls")
    gmsh.model.addPhysicalGroup(3, [box], tag=BND.volume, name="electrolyte")

    # ---- Mesh size fields ----
    # Uniform base size
    gmsh.model.mesh.setSize(gmsh.model.getEntities(0), lc)

    # Field 1: Distance from bottom (cathode) surface
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "SurfacesList", bottom_surfs)

    # Field 2: Threshold — refine near cathode
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", lc_fine)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", lc)
    gmsh.model.mesh.field.setNumber(2, "DistMin", 0)
    gmsh.model.mesh.field.setNumber(2, "DistMax", H * MESH3D.bl_ratio)

    # Field 3: Distance from top (anode) surface
    gmsh.model.mesh.field.add("Distance", 3)
    gmsh.model.mesh.field.setNumbers(3, "SurfacesList", top_surfs)

    # Field 4: Threshold — refine near anode
    gmsh.model.mesh.field.add("Threshold", 4)
    gmsh.model.mesh.field.setNumber(4, "InField", 3)
    gmsh.model.mesh.field.setNumber(4, "SizeMin", lc_fine)
    gmsh.model.mesh.field.setNumber(4, "SizeMax", lc)
    gmsh.model.mesh.field.setNumber(4, "DistMin", 0)
    gmsh.model.mesh.field.setNumber(4, "DistMax", H * MESH3D.bl_ratio)

    # Field 5: Distance from inlet
    gmsh.model.mesh.field.add("Distance", 5)
    gmsh.model.mesh.field.setNumbers(5, "SurfacesList", inlet_surfs)

    # Field 6: Threshold — refine near inlet
    gmsh.model.mesh.field.add("Threshold", 6)
    gmsh.model.mesh.field.setNumber(6, "InField", 5)
    gmsh.model.mesh.field.setNumber(6, "SizeMin", lc_inlet)
    gmsh.model.mesh.field.setNumber(6, "SizeMax", lc)
    gmsh.model.mesh.field.setNumber(6, "DistMin", 0)
    gmsh.model.mesh.field.setNumber(6, "DistMax", L * 0.1)

    # Field 7: Minimum of all threshold fields
    gmsh.model.mesh.field.add("Min", 7)
    gmsh.model.mesh.field.setNumbers(7, "FieldsList", [2, 4, 6])
    gmsh.model.mesh.field.setAsBackgroundMesh(7)

    # Disable default size from geometry
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    # ---- Generate 3D tetrahedral mesh ----
    gmsh.model.mesh.generate(3)

    # ---- Mesh statistics ----
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    num_nodes = len(node_tags)

    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=3)
    num_elements = sum(len(tags) for tags in elem_tags)

    if verbose:
        print("\n  Mesh statistics:")
        print(f"    Nodes:    {num_nodes:,}")
        print(f"    Elements: {num_elements:,} (3D tetrahedra)")
        print(
            f"    Boundary groups: inlet({BND.inlet}), outlet({BND.outlet}), "
            f"anode({BND.anode}), cathode({BND.cathode}), sides({BND.side_walls})"
        )

    # ---- Save mesh ----
    mesh_dir = Path(__file__).parent.parent / "results" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    msh_path = mesh_dir / "reactor_3d.msh"
    gmsh.write(str(msh_path))
    if verbose:
        print(f"  Saved: {msh_path}")

    gmsh.finalize()

    return str(msh_path), num_nodes, num_elements


# =============================================================================
# Mesh Convergence Study
# =============================================================================
def mesh_convergence_study(verbose: bool = True) -> dict:
    """
    Generate meshes at 3 refinement levels for convergence testing.

    Levels: coarse (lc×2), medium (lc×1), fine (lc×0.5).
    Target element counts: ~5K / ~20K / ~80K.

    Args:
        verbose: Print summary table.

    Returns:
        dict mapping level name to {path, nodes, elements, lc_factor}.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Mesh Convergence Study — 3 Refinement Levels")
        print("=" * 60)

    results = {}
    for name, factor in MESH3D.levels.items():
        if verbose:
            print(f"\n  [{name.upper()}] (lc_factor = {factor})")

        path, nodes, elements = create_reactor_mesh(
            lc_factor=factor,
            verbose=verbose,
        )

        # Rename mesh file for this level
        new_path = path.replace("reactor_3d.msh", f"reactor_3d_{name}.msh")
        if os.path.exists(new_path):
            os.remove(new_path)
        os.rename(path, new_path)

        results[name] = {
            "path": new_path,
            "nodes": nodes,
            "elements": elements,
            "lc_factor": factor,
        }

        if verbose:
            print(f"    → {new_path}")

    if verbose:
        print("\n  Summary:")
        print(f"    {'Level':<10} {'Nodes':>10} {'Elements':>10}")
        print(f"    {'-'*30}")
        for name, data in results.items():
            print(f"    {name:<10} {data['nodes']:>10,} {data['elements']:>10,}")

    return results


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.config_3d import print_3d_config

    print()
    print_3d_config()

    print("\n--- Generating Default 3D Reactor Mesh ---")

    # Generate default (medium) mesh
    msh_path, nodes, elements = create_reactor_mesh(lc_factor=1.0, verbose=True)

    # Quality report
    from milestone2.utils_3d import mesh_quality_report

    mesh_quality_report(msh_path, verbose=True)

    # Try loading into FEniCSx
    try:
        from milestone2.utils_3d import load_mesh_fenics, plot_3d_mesh

        domain, cell_tags, facet_tags = load_mesh_fenics(msh_path, verbose=True)
        print("\n  ✓ Mesh successfully loaded into FEniCSx!")

        # PyVista visualization
        plot_3d_mesh(domain, filename="mesh_3d_default", verbose=True)
    except Exception as e:
        print(f"\n  ⚠ FEniCSx mesh load failed: {e}")
        print("    (This is expected if not running in WSL2)")

    # Save mesh data
    from milestone2.utils_3d import save_data

    save_data(
        "mesh_3d_info",
        nodes=np.array([nodes]),
        elements=np.array([elements]),
    )

    print("\n" + "=" * 60)
    print("Phase 0: Mesh generation complete!")
    print(f"  Nodes:    {nodes:,}")
    print(f"  Elements: {elements:,}")
    print("=" * 60)
