"""
3D Utilities — Mesh I/O, field visualization, convergence tracking.
====================================================================
Milestone 2 — Shared utilities for 3D FEniCSx simulation pipeline.

Provides:
    - Gmsh → FEniCSx mesh loading
    - Mesh quality reporting
    - Headless PyVista 3D visualization (WSL2-compatible)
    - Convergence history logging
    - Center-plane extraction for 2D validation
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Headless backend for WSL2 (no display)
import matplotlib.pyplot as plt

from utils import PLOTS_DIR, DATA_DIR

# =============================================================================
# Output Directories
# =============================================================================
MESH_DIR = Path(__file__).parent.parent / "results" / "meshes"


def ensure_dirs():
    """Create all output directories for 3D simulation."""
    for d in [PLOTS_DIR, DATA_DIR, MESH_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Matplotlib Configuration (matches root utils.py style)
# =============================================================================
def setup_plotting():
    """Configure matplotlib for publication-quality 3D plots."""
    plt.rcParams.update(
        {
            "figure.figsize": (10, 7),
            "figure.dpi": 150,
            "font.size": 12,
            "font.family": "serif",
            "axes.labelsize": 14,
            "axes.titlesize": 16,
            "legend.fontsize": 11,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig, name, formats=("png", "pdf")):
    """Save figure in multiple formats to results/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        filepath = PLOTS_DIR / f"{name}.{fmt}"
        fig.savefig(filepath, format=fmt, bbox_inches="tight")
    print(f"  Saved: {name} ({', '.join(formats)})")


def save_data(name, **arrays):
    """Save numpy arrays to results/data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    filepath = DATA_DIR / f"{name}.npz"
    np.savez(filepath, **arrays)
    print(f"  Saved data: {filepath.name}")


# =============================================================================
# Gmsh → FEniCSx Mesh Loading
# =============================================================================
def load_mesh_fenics(msh_path, verbose=True):
    """
    Load a Gmsh .msh file into FEniCSx.

    Uses the DOLFINx 0.10 API: read_from_msh returns a MeshData object
    (not a tuple — this was a breaking change from earlier versions).

    Args:
        msh_path: Path to .msh file (str or Path).
        verbose: Print mesh info.

    Returns:
        tuple: (domain, cell_tags, facet_tags)
    """
    from dolfinx.io.gmsh import read_from_msh
    from mpi4py import MPI

    msh_path = str(msh_path)

    if verbose:
        print(f"  Loading mesh: {msh_path}")

    mesh_data = read_from_msh(msh_path, MPI.COMM_WORLD, gdim=3)
    domain = mesh_data.mesh
    cell_tags = mesh_data.cell_tags
    facet_tags = mesh_data.facet_tags

    # Create connectivity for boundary condition application
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)

    if verbose:
        num_cells = domain.topology.index_map(tdim).size_local
        num_verts = domain.topology.index_map(0).size_local
        print(f"  FEniCSx mesh: {num_verts:,} vertices, {num_cells:,} cells")

    return domain, cell_tags, facet_tags


# =============================================================================
# Mesh Quality Report
# =============================================================================
def mesh_quality_report(msh_path, verbose=True):
    """
    Print mesh quality metrics using Gmsh's SICN quality measure.

    SICN (Scaled Inverse Condition Number) ranges from -1 (inverted)
    to 1 (ideal). Elements below 0.1 are poor quality.

    Args:
        msh_path: Path to .msh file.
        verbose: Print detailed report.

    Returns:
        numpy array of element qualities.
    """
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.open(str(msh_path))

    # Get quality metrics for 3D elements
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=3)

    qualities = []
    for etype, etags in zip(elem_types, elem_tags):
        q = gmsh.model.mesh.getElementQualities(etags, "minSICN")
        qualities.extend(q)

    qualities = np.array(qualities)

    if verbose:
        print("\n  Mesh quality report (SICN):")
        print(f"    Min quality:  {np.min(qualities):.4f}")
        print(f"    Mean quality: {np.mean(qualities):.4f}")
        print(f"    Max quality:  {np.max(qualities):.4f}")
        print(f"    Elements < 0.1: {np.sum(qualities < 0.1)}")
        print(f"    Elements < 0.3: {np.sum(qualities < 0.3)}")

        if np.min(qualities) > 0:
            print("    ✓ All elements have positive quality")
        else:
            n_bad = np.sum(qualities <= 0)
            print(f"    ⚠ {n_bad} elements with zero/negative quality!")

    gmsh.finalize()
    return qualities


# =============================================================================
# 3D Visualization (PyVista, headless for WSL2)
# =============================================================================
def plot_3d_mesh(domain, filename="mesh_3d_view", verbose=True):
    """
    Render the 3D mesh using PyVista (off-screen for WSL2).

    Generates isometric view saved as PNG.

    Args:
        domain: FEniCSx mesh object.
        filename: Output filename (without extension).
        verbose: Print info.
    """
    try:
        import pyvista

        pyvista.OFF_SCREEN = True

        from dolfinx.plot import vtk_mesh

        topology, cell_types, geometry = vtk_mesh(domain, domain.topology.dim)
        grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

        plotter = pyvista.Plotter(off_screen=True, window_size=[1200, 800])
        plotter.add_mesh(
            grid,
            show_edges=True,
            edge_color="gray",
            opacity=0.7,
            color="lightblue",
        )
        plotter.add_axes()
        plotter.set_background("white")

        path = PLOTS_DIR / f"{filename}.png"
        plotter.screenshot(str(path))
        plotter.close()

        if verbose:
            print(f"  Saved: {path}")

    except Exception as e:
        if verbose:
            print(f"  ⚠ PyVista visualization skipped: {e}")


def plot_3d_field(domain, field_func, field_name, filename, verbose=True):
    """
    Render a 3D scalar field on the mesh using PyVista.

    Args:
        domain: FEniCSx mesh object.
        field_func: DOLFINx Function with scalar data.
        field_name: Label for colorbar.
        filename: Output filename (without extension).
        verbose: Print info.
    """
    try:
        import pyvista

        pyvista.OFF_SCREEN = True

        from dolfinx.plot import vtk_mesh

        topology, cell_types, geometry = vtk_mesh(domain, domain.topology.dim)
        grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

        grid.point_data[field_name] = field_func.x.array.real

        plotter = pyvista.Plotter(off_screen=True, window_size=[1200, 800])
        plotter.add_mesh(grid, scalars=field_name, cmap="viridis", show_edges=False)
        plotter.add_scalar_bar(field_name, vertical=True)
        plotter.add_axes()
        plotter.set_background("white")

        path = PLOTS_DIR / f"{filename}.png"
        plotter.screenshot(str(path))
        plotter.close()

        if verbose:
            print(f"  Saved: {path}")

    except Exception as e:
        if verbose:
            print(f"  ⚠ Field visualization skipped: {e}")


# =============================================================================
# Convergence History (RESERVED — not currently used)
# =============================================================================
# NOTE (M6): This class is reserved for future Picard iteration coupling
# in Phase 6. The current pipeline uses single-pass sequential solve
# (concentration corrections < 0.004%), so this tracker is never instantiated.
# It is retained for when full nonlinear coupling is implemented.
class ConvergenceTracker:
    """Track Picard iteration convergence history.

    RESERVED — not currently used by any module. The current pipeline
    uses single-pass sequential solve. This class will be needed when
    full nonlinear coupling (Picard/Newton) is implemented in Phase 6.

    Logs residuals for each physics module at each iteration.
    Provides CSV export and plotting.
    """

    def __init__(self):
        """Initialize empty convergence history."""
        self.history = []

    def log(self, iteration, **residuals):
        """Log residuals for one iteration.

        Args:
            iteration: Picard iteration number.
            **residuals: Named residual values (e.g., species=1e-3, energy=1e-4).
        """
        entry = {"iteration": iteration, **residuals}
        self.history.append(entry)

    def converged(self, tol):
        """Check if all residuals in the last entry are below tolerance.

        Args:
            tol: Convergence tolerance.

        Returns:
            True if converged.
        """
        if not self.history:
            return False
        last = self.history[-1]
        return all(
            v < tol
            for k, v in last.items()
            if k != "iteration" and isinstance(v, float)
        )

    def plot(self, filename="convergence_history"):
        """Plot convergence history and save."""
        if not self.history:
            return

        setup_plotting()

        fig, ax = plt.subplots(figsize=(8, 6))
        keys = [k for k in self.history[0].keys() if k != "iteration"]
        iters = [h["iteration"] for h in self.history]

        for key in keys:
            values = [h.get(key, np.nan) for h in self.history]
            ax.semilogy(iters, values, "o-", label=key, markersize=4)

        ax.set_xlabel("Picard Iteration")
        ax.set_ylabel("Residual")
        ax.set_title("Convergence History")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, filename)
        plt.close(fig)

    def save_csv(self, filename="convergence_history"):
        """Save convergence data as CSV."""
        if not self.history:
            return
        filepath = DATA_DIR / f"{filename}.csv"
        keys = list(self.history[0].keys())
        with open(filepath, "w") as f:
            f.write(",".join(keys) + "\n")
            for entry in self.history:
                vals = [str(entry.get(k, "")) for k in keys]
                f.write(",".join(vals) + "\n")
        print(f"  Saved: {filepath}")
