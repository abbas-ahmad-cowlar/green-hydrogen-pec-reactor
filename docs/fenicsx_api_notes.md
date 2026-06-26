# FEniCSx API Reference — 3D PEC Reactor Simulation

> **Purpose**: API reference and implementation notes for the FEniCSx-based 3D PEC reactor simulation.

---

## Tool Stack

| Tool | Version | Purpose | Install |
|:-----|:--------|:--------|:--------|
| **FEniCSx (DOLFINx)** | 0.9.0+ | 3D FEM solver | `sudo apt install fenicsx` (WSL2) |
| **Gmsh** | 4.12+ | 3D mesh generation | Comes with FEniCSx |
| **PyVista** | 0.44+ | 3D visualization | `pip install pyvista` |
| **PETSc** | (bundled) | Linear algebra backend | Comes with FEniCSx |
| **basix** | (bundled) | Finite element definitions | Comes with FEniCSx |

> **CRITICAL**: FEniCSx does NOT run on Windows. Must use WSL2 (Ubuntu) or native Linux.

---

## FEniCSx API Notes (Key Patterns)

The FEniCSx API has evolved significantly. Key patterns used in this project:

```python
# Elements — use basix, NOT ufl
import basix.ufl
P2 = basix.ufl.element("Lagrange", domain.topology.cell_name(), 2, shape=(3,))
P1 = basix.ufl.element("Lagrange", domain.topology.cell_name(), 1)
TH = basix.ufl.mixed_element([P2, P1])
W = fem.functionspace(domain, TH)  # lowercase 'f'

# Mesh import from Gmsh
from dolfinx.io.gmsh import read_from_msh
mesh_data = read_from_msh("file.msh", MPI.COMM_WORLD, gdim=3)
domain = mesh_data.mesh         # NOT tuple unpacking
facet_tags = mesh_data.facet_tags
cell_tags = mesh_data.cell_tags

# LinearProblem requires petsc_options_prefix
problem = dolfinx.fem.petsc.LinearProblem(
    a, L, bcs=bcs,
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="stokes3d"
)

# DOF extraction from mixed space
u_sol = wh.sub(0).collapse()
u_array = u_sol.x.array.real.reshape(-1, 3)  # (N, 3) for 3D vector
```

---

## 3D Reactor Geometry

```
┌─────────────────────────────────────────────┐
│                  Glass window                │  ← Solar illumination (z = H)
├─────────────────────────────────────────────┤
│  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  │  ← Photoanode (InGaN) at z = H
│                                             │
│         Electrolyte channel (3D)            │  ← Seawater flow (x-direction)
│                                             │
│  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  │  ← Cathode (Pt) at z = 0
└─────────────────────────────────────────────┘
```

**Dimensions** (from `config.py`):
- Channel: 10 × 10 × 1 mm (L × W × H)
- Electrode area: 1 cm²
- Material: In₀.₂Ga₀.₈N (Eg = 2.6 eV)
- Electrolyte: Seawater (pH 8.1, 546 mM Cl⁻, σ = 5 S/m)

---

## Implementation Structure (8 Phases)

The actual M2 codebase in `milestone2/`:

| Phase | File | Physics | Solver |
|:------|:-----|:--------|:-------|
| 0 | `mesh_3d.py` | Gmsh 3D geometry + boundary layer refinement | Gmsh API |
| 1 | `phase1_fluid_3d.py` | 3D Stokes flow | Taylor-Hood P2/P1, MUMPS or GMRES+hypre |
| 2 | `phase2_light_3d.py` | Beer-Lambert + Gärtner photocurrent | NumPy (analytical) |
| 3 | `phase3_electrochemistry_3d.py` | Butler-Volmer OER+CER+HER, charge-balanced | NumPy (analytical) |
| 4 | `phase4_species_3d.py` | 5-species convection-diffusion | FEniCSx P1 + SUPG |
| 5 | `phase5_heat_3d.py` | Energy equation with surface BCs | FEniCSx P1 |
| 6 | `phase6_coupled_3d.py` | Single-pass sequential coupling | Orchestrator |
| 7 | `phase7_parametric_3d.py` | Voltage/irradiance analytical sweeps | NumPy |
| 8 | `phase8_validation_3d.py` | Analytical consistency + literature comparison | NumPy |

### Solver Cascade

For Stokes flow (Phase 1), the solver uses a cascade:
1. **MUMPS** direct LU solver — works for coarse/medium meshes (up to ~40K elements)
2. **GMRES + hypre/boomeramg** iterative solver — for fine meshes (122K+ elements)
3. **Analytical Poiseuille fallback** — if both FEM solvers fail (labeled as non-FEM in output)

This cascade was implemented in commit `c2f5b08` after MUMPS memory failures on fine meshes.

---

## Hard-Won Lessons

> Extracted from M2.1 hardening experience.

1. **FEniCSx mixed-element DOF extraction** — Always use `.sub(0).collapse()` then `.x.array.real.reshape(-1, 3)`. Direct indexing fails silently.

2. **Gmsh physical groups** — Must be defined BEFORE mesh generation. Boundary markers: inlet(1), outlet(2), anode(3), cathode(4), side_walls(5), volume(10).

3. **MUMPS memory** — `ICNTL(14)=300` (300% workspace overhead) needed for meshes >10K elements. Fine meshes (>40K) require iterative solver cascade.

4. **Surface Neumann BCs** — Heat sources at electrodes must be applied as surface fluxes (W/m²), not smeared as volumetric sources (W/m³). Volumetric smearing destroys thermal boundary layers.

5. **Charge balance** — Must re-solve cathode overpotential after photocurrent capping so |j_HER| = |j_OER + j_CER| = J_op. Single-sided capping leaves HER unconstrained.

6. **WSL2 headless rendering** — Set `pyvista.OFF_SCREEN = True` and `matplotlib.use('Agg')` before any plotting imports.

---

## Common Pitfalls

1. **FEniCSx API**: Older tutorials use `ufl.VectorElement`, `ufl.FiniteElement`. Must use `basix.ufl.element()` in current versions.
2. **Gmsh → FEniCSx**: `read_from_msh` returns `MeshData` object, not a tuple.
3. **Mixed space DOFs**: `wh.sub(0).collapse()` then `.x.array.real.reshape(-1, 3)` for 3D vectors.
4. **Headless rendering**: WSL2 has no display. Use `pyvista.OFF_SCREEN = True` and `matplotlib.use('Agg')`.
5. **Memory**: 3D Taylor-Hood on 100K+ elements uses ~16 GB. Monitor with `htop`.

---

## Hardware Requirements

| Mesh Level | Elements | RAM | Solve Time | Solver |
|:-----------|:---------|:----|:-----------|:-------|
| Coarse (lc×3.0) | 7,047 | 4 GB | ~6s | MUMPS |
| Medium (lc×2.0) | 18,486 | 8 GB | ~33s | MUMPS |
| Fine (lc×1.0) | 122,993 | 16 GB | ~71s | GMRES+hypre |

---

## Reference Values (Ground Truth)

> Extracted from M2.1 audit hardening. These are the validated baseline numbers.

```
M1:   J_max    = 42.1 A/m²     (4.21 mA/cm²)
M1:   J_ph     = 19.0 A/m²     (1.90 mA/cm², Gärtner)
M1:   eta_F    = 1.24%
M1:   STH      = 0.037%         (using E_thermo = 1.23V)
M1:   Re       = 189.8
M1:   delta_T  = 6 mK

M2:   J_ph     = 29.17 A/m²    (2.92 mA/cm², Gärtner at 2.63 eV)
M2:   eta_F    = 1.24%          (matches M1)
M2:   STH      = 0.0535%        (using E_thermo = 1.23V, standardized post-audit)
```

> [!IMPORTANT]
> The M2 J_ph (29.17 A/m²) differs from M1 (19.0 A/m²) because M2 uses the full
> spectral AM1.5G integration with the updated InGaN bandgap (2.63 eV), while M1
> uses the simplified Gärtner model at 2.6 eV. Both are correct for their respective
> model fidelity levels.

---

## CER Dominance — Key Physics Insight

The Chlorine Evolution Reaction dominates the Oxygen Evolution Reaction at the
InGaN photoanode in seawater. This is the **central physical result** of the simulation:

- **η_F = 1.24%** — only ~1.2% of anodic current produces O₂; ~98.8% produces Cl₂
- **j₀_CER / j₀_OER ≈ 1000×** — CER exchange current density is 3 orders of magnitude higher
- **STH ≈ 0.05%** — physically correct for bare InGaN without OER-selective catalyst

This low efficiency is NOT a bug. It identifies that **OER-selective catalysts** (e.g., MnOx, IrOx)
are essential for practical seawater PEC operation — the key engineering insight of this work.
With catalyst coatings, literature values suggest STH could reach 3–8%.

---

## M2.1 Audit Completion Criteria

Checklist for closing out the M2.1 audit hardening milestone:

- [x] M1 Steps 4 and 8 run without crash
- [x] 3D operating point charge-balanced (|j_HER| = |j_anode|)
- [x] STH ≤ 100% everywhere (hard assertion)
- [x] J_op ≤ J_ph everywhere (hard assertion)
- [ ] Phase 8 validation genuine or GCI claim removed *(C1 — requires FEniCSx)*
- [x] No 70/30 split, no "Picard", no "Nernst-Planck" in single-pass/Fick code
- [x] Phase 5 surface BCs, not volumetric
- [ ] Phase 6 conservation integrates FEniCSx fields *(H3 — requires FEniCSx)*
- [x] No stale/impossible artifacts
- [x] STH formula consistent (standardized on 1.23V)
- [x] All docs honest about actual state
- [x] All deps pinned, `black`+`ruff` clean
- [x] Tag: `v0.3.2-milestone2-audit-clean`
