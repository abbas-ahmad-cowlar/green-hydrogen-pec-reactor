"""
Milestone 4 — Tier 3: Advanced Export & Interactive Viewers
=============================================================
Export simulation data in industry-standard formats for interactive
exploration. Creates XDMF (ParaView), VTK (universal), and
interactive HTML 3D viewers.

All exports are headless-compatible (WSL2, no X11 required).
Outputs go to results/visualizations/ subdirectories.

Dependencies: dolfinx, pyvista, matplotlib (all in environment.yml)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from datetime import datetime

from config import GEOM
from milestone2.config_3d import BND, DERIVED


# =============================================================================
# Output Directories
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
VIZ_DIR = PROJECT_ROOT / "results" / "visualizations"
XDMF_DIR = VIZ_DIR / "xdmf"
VTK_DIR = VIZ_DIR / "vtk"
INTERACTIVE_DIR = VIZ_DIR / "interactive"

ALL_EXPORT_DIRS = [VIZ_DIR, XDMF_DIR, VTK_DIR, INTERACTIVE_DIR]


def ensure_export_dirs():
    """Create all export output directories."""
    for d in ALL_EXPORT_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def _timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# =============================================================================
# T3.1 — XDMF Export for ParaView
# =============================================================================
def export_xdmf(coupled_results, verbose=True):
    """
    Export all FEniCSx solution fields as XDMF files for ParaView.

    Creates paired .xdmf + .h5 files for each physics field.
    ParaView 5.11+ can open these natively.

    Args:
        coupled_results: Output from phase6_coupled_3d.run_coupled_3d().
        verbose: Print progress.

    Returns:
        list of saved file paths.
    """
    ensure_export_dirs()
    ts = _timestamp()
    saved = []

    from dolfinx.io import XDMFFile
    from mpi4py import MPI

    flow = coupled_results["flow"]
    heat = coupled_results["heat"]
    species = coupled_results["species"]

    # Export velocity field
    try:
        u_sol = flow["u_solution"]
        path = XDMF_DIR / f"phase1_velocity_{ts}.xdmf"
        with XDMFFile(MPI.COMM_WORLD, str(path), "w") as xdmf:
            xdmf.write_mesh(flow["domain"])
            xdmf.write_function(u_sol, t=0.0)
        saved.append(path)
        if verbose:
            print(f"  Saved: {path.name}")
    except Exception as e:
        if verbose:
            print(f"  ⚠ Velocity XDMF failed: {e}")

    # Export pressure field
    try:
        p_sol = flow.get("p_solution")
        if p_sol is not None:
            path = XDMF_DIR / f"phase1_pressure_{ts}.xdmf"
            with XDMFFile(MPI.COMM_WORLD, str(path), "w") as xdmf:
                xdmf.write_mesh(flow["domain"])
                xdmf.write_function(p_sol, t=0.0)
            saved.append(path)
            if verbose:
                print(f"  Saved: {path.name}")
    except Exception as e:
        if verbose:
            print(f"  ⚠ Pressure XDMF failed: {e}")

    # Export temperature field
    try:
        T_sol = heat["T_solution"]
        path = XDMF_DIR / f"phase5_temperature_{ts}.xdmf"
        with XDMFFile(MPI.COMM_WORLD, str(path), "w") as xdmf:
            xdmf.write_mesh(heat["domain"])
            xdmf.write_function(T_sol, t=0.0)
        saved.append(path)
        if verbose:
            print(f"  Saved: {path.name}")
    except Exception as e:
        if verbose:
            print(f"  ⚠ Temperature XDMF failed: {e}")

    # Export species fields
    species_solutions = species.get("species_solutions", {})
    for sp_name, sp_sol in species_solutions.items():
        try:
            path = XDMF_DIR / f"phase4_{sp_name}_{ts}.xdmf"
            with XDMFFile(MPI.COMM_WORLD, str(path), "w") as xdmf:
                xdmf.write_mesh(species["domain"])
                xdmf.write_function(sp_sol, t=0.0)
            saved.append(path)
            if verbose:
                print(f"  Saved: {path.name}")
        except Exception as e:
            if verbose:
                print(f"  ⚠ {sp_name} XDMF failed: {e}")

    # Write README
    readme_path = XDMF_DIR / "README_xdmf.md"
    readme_path.write_text(
        "# XDMF Export Files\n\n"
        "These files can be opened in ParaView 5.11+ for interactive 3D exploration.\n\n"
        "## Opening in ParaView\n\n"
        "1. Open ParaView\n"
        "2. File → Open → select any `.xdmf` file\n"
        "3. Click 'Apply' in the Properties panel\n"
        "4. Use the Coloring dropdown to select the field\n\n"
        "## Files\n\n"
        f"- `phase1_velocity_*.xdmf` — 3D velocity field (P2 vector)\n"
        f"- `phase1_pressure_*.xdmf` — Pressure field (P1 scalar)\n"
        f"- `phase5_temperature_*.xdmf` — Temperature field\n"
        f"- `phase4_*_*.xdmf` — Species concentration fields "
        "(OH, Cl, O2, H2, Cl2)\n\n"
        "Each `.xdmf` file is paired with an `.h5` file containing the data.\n"
    )
    saved.append(readme_path)
    if verbose:
        print(f"  Saved: {readme_path.name}")

    return saved


# =============================================================================
# T3.2 — Interactive HTML 3D Viewer (Self-Contained)
# =============================================================================
def export_html_viewer(domain, u_solution, verbose=True):
    """
    Export a self-contained HTML with multiple interactive 3D model-viewer
    scenes. Each scene is a glTF model embedded as a base64 blob URL —
    works with file://, no server needed.

    Scenes:
        1. Full exterior mesh with velocity coloring
        2. Y-clip revealing internal parabolic velocity profile
        3. Z-clip (horizontal cut) showing top-down flow structure

    Args:
        domain: FEniCSx mesh.
        u_solution: DOLFINx Function (vector, velocity).
        verbose: Print progress.

    Returns:
        list of saved file paths.
    """
    import pyvista as pv
    pv.OFF_SCREEN = True

    ensure_export_dirs()
    ts = _timestamp()
    saved = []

    from dolfinx.plot import vtk_mesh
    from dolfinx import fem
    import base64
    import json
    import tempfile

    # Create grid with velocity
    topology, cell_types, geometry = vtk_mesh(domain, domain.topology.dim)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    V_p1 = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    u_p1 = fem.Function(V_p1)
    u_p1.interpolate(u_solution)

    u_p1_arr = u_p1.x.array.real
    n_p1_dofs = V_p1.dofmap.index_map.size_local
    u_p1_reshaped = u_p1_arr[:n_p1_dofs * 3].reshape(n_p1_dofs, 3)
    u_mag = np.sqrt(np.sum(u_p1_reshaped**2, axis=1))
    grid.point_data["velocity_mm_s"] = u_mag * 1e3

    H = GEOM.height
    L = GEOM.length
    W = GEOM.width
    num_cells = domain.topology.index_map(domain.topology.dim).size_local
    u_max_mm = float(np.max(u_mag * 1e3))

    def _export_gltf_base64(setup_fn):
        """Render scene to glTF and return base64 string."""
        plotter = pv.Plotter(off_screen=True)
        setup_fn(plotter)
        with tempfile.NamedTemporaryFile(suffix=".gltf", delete=False) as tmp:
            tmp_path = tmp.name
        plotter.export_gltf(tmp_path)
        plotter.close()
        with open(tmp_path, "rb") as f:
            data = f.read()
        import os
        os.unlink(tmp_path)
        return base64.b64encode(data).decode("ascii")

    if verbose:
        print("  Exporting 3 interactive 3D scenes...")

    scenes = []

    # Scene 1: Full exterior
    def setup_exterior(p):
        p.add_mesh(grid, scalars="velocity_mm_s", cmap="viridis",
                   show_edges=False, opacity=0.9)
    b64 = _export_gltf_base64(setup_exterior)
    scenes.append(("Full Exterior", b64,
        "Full reactor mesh with velocity coloring. "
        f"The channel is {L*1e3:.0f}×{W*1e3:.0f}×{H*1e3:.0f} mm "
        f"({num_cells:,} elements). Drag to rotate, scroll to zoom."))
    if verbose:
        print("    ✓ Scene 1/3: Full exterior")

    # Scene 2: Y-clip (mid-plane) showing parabolic profile
    def setup_yclip(p):
        clipped = grid.clip("y", origin=(0, W/2, 0))
        p.add_mesh(clipped, scalars="velocity_mm_s", cmap="viridis",
                   show_edges=False)
    b64 = _export_gltf_base64(setup_yclip)
    scenes.append(("Interior: Y-Clip", b64,
        "Sliced at Y-midplane to reveal internal flow. "
        f"u_max = {u_max_mm:.3f} mm/s at channel center. "
        "The parabolic Poiseuille profile is visible."))
    if verbose:
        print("    ✓ Scene 2/3: Y-clip interior")

    # Scene 3: Z-clip (horizontal cut) showing flow structure
    def setup_zclip(p):
        clipped = grid.clip("z", origin=(0, 0, H * 0.5))
        p.add_mesh(clipped, scalars="velocity_mm_s", cmap="viridis",
                   show_edges=False)
    b64 = _export_gltf_base64(setup_zclip)
    scenes.append(("Interior: Z-Clip", b64,
        "Horizontal slice at z=H/2 showing velocity distribution "
        f"at the channel midplane. Re = {DERIVED.Re():.1f} (laminar Stokes)."))
    if verbose:
        print("    ✓ Scene 3/3: Z-clip interior")

    # Build tab buttons HTML
    tabs_html = ""
    for i, (title, _, _) in enumerate(scenes):
        active = " active" if i == 0 else ""
        tabs_html += (f'<button class="tab{active}" '
                      f'onclick="switchScene({i})">{title}</button>')

    # Build scene data as JS array
    scene_data_js = "const sceneData = [\n"
    for title, b64_data, desc in scenes:
        # Escape for JS string
        desc_esc = desc.replace("'", "\\'")
        scene_data_js += (f"  {{title: '{title}', "
                         f"gltf: '{b64_data}', "
                         f"desc: '{desc_esc}'}},\n")
    scene_data_js += "];"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PEC Reactor — Interactive 3D Physics Viewer</title>
<script type="module"
    src="https://unpkg.com/@google/model-viewer/dist/model-viewer.min.js">
</script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e0e0e0; min-height: 100vh;
    display: flex; flex-direction: column;
}}
.header {{
    text-align: center; padding: 20px 16px 12px;
    background: rgba(0,0,0,0.4);
    border-bottom: 1px solid rgba(0,212,255,0.2);
}}
.header h1 {{
    font-size: 1.5em; color: #00d4ff;
    text-shadow: 0 0 20px rgba(0,212,255,0.3);
}}
.header p {{ color: #aaa; margin-top: 4px; font-size: 0.9em; }}
.stats {{
    display: flex; justify-content: center; gap: 24px;
    padding: 12px; flex-wrap: wrap;
    background: rgba(0,0,0,0.2);
}}
.stat {{
    text-align: center; padding: 8px 16px;
}}
.stat .value {{
    font-size: 1.2em; color: #00d4ff; font-weight: bold;
    text-shadow: 0 0 10px rgba(0,212,255,0.3);
}}
.stat .label {{ font-size: 0.75em; color: #888; }}
.tabs {{
    display: flex; justify-content: center; gap: 8px;
    padding: 12px; background: rgba(0,0,0,0.2);
    border-bottom: 1px solid rgba(255,255,255,0.05);
}}
.tab {{
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.15);
    color: #ccc; padding: 10px 20px;
    border-radius: 8px; cursor: pointer; font-size: 0.95em;
    transition: all 0.3s ease;
}}
.tab:hover {{
    background: rgba(0,212,255,0.1);
    border-color: rgba(0,212,255,0.4);
    color: #fff;
}}
.tab.active {{
    background: rgba(0,212,255,0.2);
    border-color: #00d4ff;
    color: #00d4ff;
    box-shadow: 0 0 15px rgba(0,212,255,0.2);
}}
.viewer-container {{
    flex: 1; position: relative; min-height: 500px;
}}
model-viewer {{
    width: 100%; height: 100%;
    position: absolute; top: 0; left: 0;
    --poster-color: transparent;
    background: transparent;
}}
.desc {{
    position: absolute; bottom: 16px; left: 16px; right: 16px;
    background: rgba(0,0,0,0.75); backdrop-filter: blur(12px);
    border-radius: 10px; padding: 14px 18px;
    border: 1px solid rgba(0,212,255,0.15);
    font-size: 0.9em; line-height: 1.5; color: #ddd;
}}
.desc .title {{
    color: #00d4ff; font-weight: 600; margin-bottom: 4px;
    font-size: 1em;
}}
.controls-hint {{
    position: absolute; top: 12px; right: 16px;
    color: rgba(255,255,255,0.5); font-size: 0.8em;
    background: rgba(0,0,0,0.4); padding: 6px 12px;
    border-radius: 6px;
}}
.footer {{
    text-align: center; padding: 10px; color: #555;
    font-size: 0.75em;
    border-top: 1px solid rgba(255,255,255,0.05);
}}
</style>
</head>
<body>

<div class="header">
    <h1>🔬 PEC Reactor — Interactive 3D Physics Viewer</h1>
    <p>In₀.₂Ga₀.₈N Photoanode / Seawater Electrolyte | FEniCSx P2/P1 Taylor-Hood</p>
</div>

<div class="stats">
    <div class="stat">
        <div class="value">{num_cells:,}</div>
        <div class="label">Mesh Elements</div>
    </div>
    <div class="stat">
        <div class="value">{u_max_mm:.3f}</div>
        <div class="label">u_max (mm/s)</div>
    </div>
    <div class="stat">
        <div class="value">{DERIVED.Re():.1f}</div>
        <div class="label">Reynolds Number</div>
    </div>
    <div class="stat">
        <div class="value">{L*1e3:.0f}×{W*1e3:.0f}×{H*1e3:.0f}</div>
        <div class="label">Channel (mm)</div>
    </div>
</div>

<div class="tabs">
    {tabs_html}
</div>

<div class="viewer-container">
    <model-viewer id="viewer"
        auto-rotate camera-controls
        shadow-intensity="0.5"
        exposure="1.2"
        alt="PEC Reactor 3D Model">
    </model-viewer>
    <div class="controls-hint">
        🖱️ Drag to rotate · Scroll to zoom · Shift+drag to pan
    </div>
    <div class="desc" id="desc">
        <div class="title" id="desc-title"></div>
        <div id="desc-text"></div>
    </div>
</div>

<div class="footer">
    Generated by PEC Reactor Visualization Pipeline (Milestone 4) | {ts}
</div>

<script>
{scene_data_js}

const viewer = document.getElementById('viewer');
const descTitle = document.getElementById('desc-title');
const descText = document.getElementById('desc-text');
const tabs = document.querySelectorAll('.tab');
let currentScene = 0;

function switchScene(idx) {{
    tabs[currentScene].classList.remove('active');
    currentScene = idx;
    tabs[currentScene].classList.add('active');

    const scene = sceneData[idx];
    descTitle.textContent = scene.title;
    descText.textContent = scene.desc;

    // Decode base64 glTF and create blob URL
    const raw = atob(scene.gltf);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const blob = new Blob([bytes], {{type: 'model/gltf+json'}});
    const url = URL.createObjectURL(blob);
    viewer.src = url;
}}

// Load first scene
switchScene(0);
</script>
</body>
</html>"""

    html_path = INTERACTIVE_DIR / f"reactor_3d_interactive_{ts}.html"
    html_path.write_text(html_content, encoding="utf-8")
    saved.append(html_path)

    if verbose:
        size_mb = html_path.stat().st_size / (1024 * 1024)
        print(f"  Saved: {html_path.name} ({size_mb:.1f} MB, self-contained)")

    return saved


# =============================================================================
# T3.3 — VTK Legacy Export
# =============================================================================
def export_vtk(coupled_results, verbose=True):
    """
    Export solution fields as VTK legacy files for maximum compatibility.

    Args:
        coupled_results: Output from phase6_coupled_3d.run_coupled_3d().
        verbose: Print progress.

    Returns:
        list of saved file paths.
    """
    import pyvista
    pyvista.OFF_SCREEN = True

    ensure_export_dirs()
    ts = _timestamp()
    saved = []

    from dolfinx.plot import vtk_mesh
    from dolfinx import fem

    flow = coupled_results["flow"]
    heat = coupled_results["heat"]
    species = coupled_results["species"]
    domain = flow["domain"]

    # Velocity VTK
    try:
        topology, cell_types, geometry = vtk_mesh(domain, domain.topology.dim)
        grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

        V_p1 = fem.functionspace(domain, ("Lagrange", 1, (3,)))
        u_p1 = fem.Function(V_p1)
        u_p1.interpolate(flow["u_solution"])

        u_arr = u_p1.x.array.real
        n_dofs = V_p1.dofmap.index_map.size_local
        u_reshaped = u_arr[:n_dofs * 3].reshape(n_dofs, 3)
        u_mag = np.sqrt(np.sum(u_reshaped**2, axis=1))
        grid.point_data["velocity_magnitude_m_s"] = u_mag
        grid.point_data["velocity_vector_m_s"] = u_reshaped

        path = VTK_DIR / f"velocity_{ts}.vtk"
        grid.save(str(path))
        saved.append(path)
        if verbose:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  Saved: {path.name} ({size_mb:.1f} MB)")
    except Exception as e:
        if verbose:
            print(f"  ⚠ Velocity VTK failed: {e}")

    # Temperature VTK
    try:
        h_domain = heat["domain"]
        topo, ctypes, geom = vtk_mesh(h_domain, h_domain.topology.dim)
        t_grid = pyvista.UnstructuredGrid(topo, ctypes, geom)

        T_arr = heat["T_solution"].x.array.real
        n_pts = t_grid.n_points
        t_grid.point_data["temperature_K"] = T_arr[:n_pts]
        t_grid.point_data["delta_T_mK"] = (
            T_arr[:n_pts] - heat.get("T_inlet", 298.15)
        ) * 1e3

        path = VTK_DIR / f"temperature_{ts}.vtk"
        t_grid.save(str(path))
        saved.append(path)
        if verbose:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  Saved: {path.name} ({size_mb:.1f} MB)")
    except Exception as e:
        if verbose:
            print(f"  ⚠ Temperature VTK failed: {e}")

    # Species VTK (Cl⁻ as representative)
    species_solutions = species.get("species_solutions", {})
    cl_sol = species_solutions.get("Cl")
    if cl_sol is not None:
        try:
            s_domain = species["domain"]
            topo, ctypes, geom = vtk_mesh(s_domain, s_domain.topology.dim)
            s_grid = pyvista.UnstructuredGrid(topo, ctypes, geom)
            c_arr = cl_sol.x.array.real
            n_pts = s_grid.n_points
            s_grid.point_data["Cl_concentration_mol_m3"] = c_arr[:n_pts]

            path = VTK_DIR / f"chloride_{ts}.vtk"
            s_grid.save(str(path))
            saved.append(path)
            if verbose:
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  Saved: {path.name} ({size_mb:.1f} MB)")
        except Exception as e:
            if verbose:
                print(f"  ⚠ Chloride VTK failed: {e}")

    return saved


# =============================================================================
# T3.4 — Tier 3 Orchestrator
# =============================================================================
def run_tier3_exports(coupled_results=None, verbose=True):
    """
    Run all Tier 3 exports (XDMF, HTML, VTK).

    Called by pipeline when --export flag is passed.

    Args:
        coupled_results: Output from phase6_coupled_3d.run_coupled_3d().
        verbose: Print progress.

    Returns:
        dict with status, timing, and file lists.
    """
    import time

    ensure_export_dirs()
    all_files = []
    timings = {}
    errors = []

    if verbose:
        print("=" * 60)
        print("Milestone 4: Tier 3 — Advanced Export & Interactive Viewers")
        print("=" * 60)

    if coupled_results is None:
        if verbose:
            print("  Running coarse coupled solve for export data...")
        from milestone2.phase6_coupled_3d import run_coupled_3d
        coupled_results = run_coupled_3d(
            lc_factor=2.0, V_applied=1.8, verbose=verbose
        )

    flow = coupled_results["flow"]

    # T3.1: XDMF
    if verbose:
        print(f"\n{'─'*40}")
        print("T3.1: XDMF Export for ParaView")
        print(f"{'─'*40}")
    t0 = time.time()
    try:
        files = export_xdmf(coupled_results, verbose=verbose)
        all_files.extend(files)
    except Exception as e:
        errors.append(("T3.1_xdmf", str(e)))
        if verbose:
            print(f"  ⚠ WARNING: T3.1 failed: {e}")
    timings["T3.1_xdmf"] = time.time() - t0

    # T3.2: HTML viewer
    if verbose:
        print(f"\n{'─'*40}")
        print("T3.2: Interactive HTML 3D Viewer")
        print(f"{'─'*40}")
    t0 = time.time()
    try:
        files = export_html_viewer(
            flow["domain"], flow["u_solution"], verbose=verbose
        )
        all_files.extend(files)
    except Exception as e:
        errors.append(("T3.2_html", str(e)))
        if verbose:
            print(f"  ⚠ WARNING: T3.2 failed: {e}")
    timings["T3.2_html"] = time.time() - t0

    # T3.3: VTK
    if verbose:
        print(f"\n{'─'*40}")
        print("T3.3: VTK Legacy Export")
        print(f"{'─'*40}")
    t0 = time.time()
    try:
        files = export_vtk(coupled_results, verbose=verbose)
        all_files.extend(files)
    except Exception as e:
        errors.append(("T3.3_vtk", str(e)))
        if verbose:
            print(f"  ⚠ WARNING: T3.3 failed: {e}")
    timings["T3.3_vtk"] = time.time() - t0

    # Summary
    total_time = sum(timings.values())
    if verbose:
        print(f"\n{'═'*60}")
        print("TIER 3 EXPORT SUMMARY")
        print(f"{'═'*60}")
        print(f"  Total files: {len(all_files)}")
        print(f"  Total time:  {total_time:.1f}s")
        print(f"  Errors:      {len(errors)}")
        if errors:
            for name, err in errors:
                print(f"    ⚠ {name}: {err}")
        for f in all_files:
            fname = f.name if hasattr(f, 'name') else Path(f).name
            print(f"    ✓ {fname}")

    return {
        "files": [str(f) for f in all_files],
        "timings": timings,
        "total_time": total_time,
        "errors": errors,
        "n_files": len(all_files),
    }


if __name__ == "__main__":
    print("\nM4 Tier 3 — Export Pipeline Test")
    print("Requires FEniCSx (WSL2). Run with:")
    print("  python3 milestone2/export_3d.py")
    print()

    result = run_tier3_exports(verbose=True)
    print(f"\nDone! Generated {result['n_files']} files.")
