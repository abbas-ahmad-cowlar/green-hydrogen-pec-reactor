"""
3D Simulation Configuration
=============================
Milestone 2 — Full 3D Model

Extends root config.py with 3D-specific mesh, solver, and geometry parameters
for the FEniCSx + Gmsh simulation pipeline.

Uses InGaN/seawater material system from root config.py.
Geometry: 1 cm × 1 cm × 1 mm channel (from GEOM).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dataclasses import dataclass, field
from config import (  # noqa: F401
    CONST,
    SEMI,
    ELEC,
    OER,
    HER,
    CER,
    GEOM,
    OPS,
    NUM,
    SCALE,
    am15g_spectrum,
    gan_absorption_spectrum,
)


# =============================================================================
# 3D Mesh Parameters
# =============================================================================
@dataclass
class Mesh3DConfig:
    """Gmsh mesh generation parameters for 3D reactor geometry.

    Three resolution levels for mesh convergence study:
        coarse: lc_factor=2.0 → ~5K elements
        medium: lc_factor=1.0 → ~20K elements
        fine:   lc_factor=0.5 → ~80K elements

    Boundary layer refinement near electrodes uses Distance+Threshold
    fields in Gmsh for resolving concentration and thermal boundary layers.
    """

    # Characteristic lengths (scaled by lc_factor)
    lc_bulk: float = 2e-4  # Bulk mesh size [m] — 0.2 mm
    lc_electrode: float = 5e-5  # Fine mesh near electrodes [m] — 0.05 mm
    lc_inlet: float = 1e-4  # Mesh size near inlet/outlet [m] — 0.1 mm

    # Boundary layer refinement
    bl_ratio: float = 0.3  # Fraction of H for refinement zone

    # Quality targets
    max_aspect_ratio: float = 10.0
    min_quality_sicn: float = 0.1  # Minimum acceptable SICN quality

    # Resolution levels (lc_factor multipliers)
    # Solver cascade: MUMPS (direct) → GMRES+hypre (iterative).
    # MUMPS works for coarse/medium. GMRES+hypre handles fine mesh (122k elements).
    levels: dict = field(
        default_factory=lambda: {
            "coarse": 3.0,
            "medium": 2.0,
            "fine": 1.0,
        }
    )


# =============================================================================
# 3D Solver Parameters
# =============================================================================
@dataclass
class Solver3DConfig:
    """3D solver parameters for FEniCSx simulations.

    Stokes: Direct solver (MUMPS) — reliable for 3D Taylor-Hood.
    Species/Heat: Iterative (GMRES+ILU) — more memory efficient.
    Picard: Under-relaxation ω=0.3 for coupled stability.
    """

    # Stokes solver
    stokes_ksp: str = "preonly"
    stokes_pc: str = "lu"
    stokes_solver: str = "mumps"

    # Species/heat solver
    species_ksp: str = "gmres"
    species_pc: str = "ilu"
    species_rtol: float = 1e-8

    # Picard coupling
    max_picard_iter: int = 50
    picard_tol: float = 1e-4
    omega: float = 0.3  # Under-relaxation factor
    omega_min: float = 0.1  # Minimum if divergent


# =============================================================================
# Boundary Markers (consistent between Gmsh and FEniCSx)
# =============================================================================
@dataclass(frozen=True)
class BoundaryMarkers:
    """Physical group tags for boundary identification.

    These must match the tags assigned in mesh_3d.py Gmsh generation.
    """

    inlet: int = 1
    outlet: int = 2
    anode: int = 3  # Top wall (photoanode, z = H)
    cathode: int = 4  # Bottom wall (dark cathode, z = 0)
    side_walls: int = 5
    volume: int = 10


# =============================================================================
# Derived Quantities
# =============================================================================
@dataclass
class DerivedQuantities:
    """Pre-computed physical quantities for 3D simulation.

    Computed from root config.py values. Read-only reference.
    """

    @staticmethod
    def u_avg() -> float:
        """Mean inlet velocity [m/s] from flow rate and channel cross-section."""
        return OPS.flow_rate / (GEOM.width * GEOM.height)

    @staticmethod
    def u_max() -> float:
        """Maximum Poiseuille velocity [m/s] (1.5 × u_avg)."""
        return 1.5 * DerivedQuantities.u_avg()

    @staticmethod
    def Re() -> float:
        """Reynolds number based on hydraulic diameter."""
        D_h = 2 * GEOM.height  # Hydraulic diameter for parallel plates
        return ELEC.density * DerivedQuantities.u_avg() * D_h / ELEC.viscosity

    @staticmethod
    def Pe_species(D: float) -> float:
        """Species Peclet number: u_avg * H / D."""
        return DerivedQuantities.u_avg() * GEOM.height / D

    @staticmethod
    def Pe_thermal() -> float:
        """Thermal Peclet number."""
        alpha_th = ELEC.k_thermal / (ELEC.density * ELEC.c_p)
        return DerivedQuantities.u_avg() * GEOM.height / alpha_th


# =============================================================================
# Module-level instances
# =============================================================================
MESH3D = Mesh3DConfig()
SOLVER3D = Solver3DConfig()
BND = BoundaryMarkers()
DERIVED = DerivedQuantities()


# =============================================================================
# Print Summary
# =============================================================================
def print_3d_config():
    """Print 3D simulation configuration summary."""
    print("=" * 60)
    print("3D PEC Reactor Configuration (InGaN / Seawater)")
    print("=" * 60)
    print(
        f"  Channel:     {GEOM.length*1e3:.0f} × {GEOM.width*1e3:.0f} "
        f"× {GEOM.height*1e3:.0f} mm"
    )
    print(f"  Electrode:   {GEOM.electrode_area*1e4:.1f} cm²")
    print(f"  u_avg:       {DERIVED.u_avg()*1e3:.3f} mm/s")
    print(f"  u_max:       {DERIVED.u_max()*1e3:.3f} mm/s")
    print(f"  Re:          {DERIVED.Re():.1f}")
    print(f"  Flow rate:   {OPS.flow_rate*1e6:.2f} mL/s")
    print(f"  T_inlet:     {OPS.T - 273.15:.1f}°C")
    print(f"  Irradiance:  {OPS.irradiance:.0f} W/m²")
    print(f"  Pe(OH⁻):     {DERIVED.Pe_species(ELEC.D_OH):.0f}")
    print(f"  Pe(thermal): {DERIVED.Pe_thermal():.0f}")
    print(f"  Mesh levels: {list(MESH3D.levels.keys())}")
    print("=" * 60)


if __name__ == "__main__":
    print_3d_config()
