# Green Hydrogen PEC Reactor — Multiphysics Simulation

A from-scratch, finite-element multiphysics model of a **photoelectrochemical (PEC) reactor** for solar-driven green-hydrogen production from **seawater**, built entirely on the open-source [FEniCSx](https://fenicsproject.org/) stack — no commercial solvers (COMSOL, Aspen, etc.).

The reactor uses an **In₀.₂Ga₀.₈N photoanode** and runs in seawater electrolyte, so the model deliberately includes the **chlorine evolution reaction (CER)** that competes with oxygen evolution — the effect that ultimately caps hydrogen selectivity in real seawater devices.

The project builds up in dimensional complexity (1D electrode → 2D cross-section → fully coupled 3D reactor), verifies the 3D solution with a grid-convergence study, projects the unit cell to plant scale, and ships an interactive **Three.js digital-twin dashboard** for exploring the results in the browser.

---

## What's modeled — six coupled physics domains

| # | Domain | Physics |
|:--|:-------|:--------|
| 1 | **Light absorption** | Beer–Lambert attenuation over the AM1.5G spectrum, InGaN absorption, carrier-generation profile |
| 2 | **Charge transport** | Depletion-approximation drift–diffusion, Gärtner photocurrent, SRH recombination |
| 3 | **Electrochemistry** | Butler–Volmer kinetics for **OER + HER + CER**, charge-balanced operating point |
| 4 | **Species transport** | Convection–diffusion of 5 species (OH⁻, Cl⁻, O₂, H₂, Cl₂) with SUPG stabilization |
| 5 | **Fluid dynamics** | Laminar seawater flow, Stokes equations, Taylor–Hood P2/P1 elements |
| 6 | **Heat transfer** | Steady convection–diffusion energy equation with electrode surface heat sources |

All six are solved on a shared 3D reactor geometry and coupled in a single sequential pipeline.

---

## Key results

These numbers are produced by the code in this repository; the supporting figures live in `results/` and the full methodology in `docs/`.

### 3D coupled reactor (Milestone 2)

| Metric | Value | Notes |
|:-------|:------|:------|
| Fine mesh | **122,993 tetrahedral elements** (30,191 nodes, 637k DOFs) | three-level coarse/medium/fine study |
| Photocurrent density, J_ph | 29.2 A/m² (2.92 mA/cm²) | Gärtner model on the electrode surface |
| **Faradaic efficiency, η_F** | **1.24%** | consistent across mesh levels and with the 1D baseline |
| Solar-to-hydrogen, STH | ~0.045% | E_thermo = 1.23 V (Gibbs / DOE convention) |
| Reynolds number | 189.8 | laminar |
| Charge balance | imbalance ≈ 1e-16 | enforced by root-finding the cathode overpotential |

### Grid convergence (GCI)

A genuine three-level FEniCSx mesh study (7k → 18k → 123k elements) with Richardson extrapolation:

- Velocity field converges at order **p ≈ 6.4**, consistent with P2 elements resolving the smooth Poiseuille profile.
- All conservation diagnostics hold: mass balance verified, charge balance to machine precision, all species concentrations positive, STH ≤ 100% asserted.

Details and the literature comparison are in [`docs/validation_report.md`](docs/validation_report.md).

### The central finding — CER caps efficiency in seawater

For a **bare InGaN photoanode in seawater**, the chlorine evolution reaction out-competes oxygen evolution (the modeled exchange-current ratio j₀_CER/j₀_OER ≈ 1000×). The result is a Faradaic efficiency of only **~1.24%**, which directly limits STH.

This is the physically correct, and arguably the most useful, outcome of the study: it quantifies *why* unmodified seawater PEC is impractical and shows that an **OER-selective catalyst/coating** (e.g. MnOₓ, NiFe, IrO₂) is the real lever for competitive performance — not reactor geometry alone. The reported efficiencies are intentionally not "fixed" upward; the low values are the finding.

### Plant-scale projection (Milestone 3)

The unit-cell performance is projected to industrial targets (1,000 and 5,000 kg H₂/day) under representative coastal solar conditions, sizing electrode area, module count, and seawater intake. Exports for downstream techno-economic / process tools (CSV / JSON / NPZ) are produced by `scaleup/aspen_export.py`.

---

## Figures & visualizations

Generated outputs are committed under `results/` so the repo is browsable without a FEniCSx install:

- `results/plots/` — publication-quality PNG/PDF for every step and phase (J–V curves, spectra, velocity/temperature/species fields, parametric sweeps).
- `results/visualizations/3d_renders/` — PyVista field renders (velocity, temperature, chloride depletion, photocurrent on the electrode).
- `results/visualizations/composite/` — the six-physics composite panel and the mesh-convergence comparison.
- `results/visualizations/animations/` — rotating 3D field GIFs and a voltage-sweep animation.
- `results/visualizations/{xdmf,vtk}/` — ParaView-ready field exports.
- `results/visualizations/interactive/` — standalone HTML 3D viewers.

---

## Interactive 3D digital twin

`dashboard/` is a self-contained [Vite](https://vitejs.dev/) + [Three.js](https://threejs.org/) + [D3](https://d3js.org/) web app — a **digital twin** of the reactor. It loads pre-computed simulation data (parametric sweeps as JSON, the 3D mesh as glTF) and lets you:

- orbit/zoom a 3D reactor model with full, Y-clip and Z-clip interior views,
- watch a GPU particle system trace the Poiseuille flow field,
- drag sliders (voltage, flow, irradiance, channel height, temperature, indium fraction) and see STH, η_F, J_op and an interactive J–V curve update instantly.

Because the FEniCSx fields are pre-computed, the dashboard runs entirely client-side — the sliders do fast lookups/scaling, giving a real-time *feel* without re-solving the FEM.

```bash
cd dashboard
npm install
npm run dev          # http://localhost:5173
```

The pre-computed data in `dashboard/data/` is committed, so the dashboard runs out of the box. To regenerate it from the simulation, run `python dashboard/precompute.py` (requires the FEniCSx environment below).

---

## Project layout

```
.
├── config.py                 # Single source of truth: InGaN/seawater material + kinetics constants
├── utils.py                  # Shared plotting / data / physics helpers
│
├── milestone1/               # 1D + 2D models
│   ├── step1_light_absorption.py    # Beer–Lambert, AM1.5G, generation profile
│   ├── step2_charge_transport.py    # Depletion drift–diffusion, Gärtner photocurrent
│   ├── step3_electrochemistry.py    # Butler–Volmer OER / HER / CER
│   ├── step4_coupled_1d.py          # Coupled 1D operating point + J–V
│   ├── step5_fluid_flow_2d.py       # 2D Stokes (FEniCSx, Taylor–Hood)
│   ├── step6_heat_transfer_2d.py    # 2D convection–diffusion heat
│   ├── step7_coupled_2d.py          # Full coupled 2D reactor
│   └── step8_parametric_studies.py  # Irradiance / temperature / bandgap sweeps
│
├── milestone2/               # 3D FEniCSx + Gmsh model (phases 0–8)
│   ├── mesh_3d.py                   # Gmsh 3D geometry + tetrahedral mesh
│   ├── phase1_fluid_3d.py … phase8_validation_3d.py
│   ├── config_3d.py, utils_3d.py    # 3D config + PyVista/mesh helpers
│   ├── visualize_3d.py              # 3D render pipeline
│   └── export_3d.py                 # XDMF / VTK / HTML / glTF exports
│
├── scaleup/                  # Unit cell → module → plant projection
│   ├── unit_cell_performance.py, module_scaling.py
│   ├── kenya_projection.py, aspen_export.py
│
├── scripts/
│   └── run_all_pipelines.py  # Full M1 + M2 (GCI + coupled) + M3 run
│
├── dashboard/                # Interactive Three.js / D3 digital-twin web app
├── results/                  # Committed figures, renders, meshes, summary data
└── docs/                     # approximations.md, validation_report.md, fenicsx_api_notes.md
```

---

## Running the simulation

FEniCSx (DOLFINx) is required for the FEM steps (Milestone 1 steps 5–8 and all of Milestone 2). The 1D steps (1–4) and the scale-up projection need only NumPy/SciPy/Matplotlib.

### Quick start — analytical steps, no FEM

```bash
pip install numpy scipy matplotlib
python milestone1/step1_light_absorption.py
```

### Full setup — Conda (Linux / macOS / WSL2)

```bash
conda env create -f environment.yml
conda activate pec-sim
python milestone1/step5_fluid_flow_2d.py
```

### Full setup — WSL2 (Windows)

FEniCSx does not run natively on Windows; use WSL2 Ubuntu:

```bash
# One-time, from an admin PowerShell:
wsl --install Ubuntu

# Inside Ubuntu, install FEniCSx from the official PPA:
sudo add-apt-repository -y ppa:fenics-packages/fenics
sudo apt-get update
sudo apt-get install -y fenicsx python3-dolfinx python3-matplotlib python3-scipy

# Run a FEM step:
python3 milestone1/step5_fluid_flow_2d.py
```

### Whole pipeline

```bash
# Runs M1 + M2 (GCI + fine coupled solve) + M3. Takes a few hours on a laptop.
python scripts/run_all_pipelines.py
```

Each run archives the previous `results/` into a timestamped snapshot before overwriting, so runs are never lost.

> **Environment note:** the stack is pinned to **NumPy 1.26.x** — DOLFINx, PETSc and mpi4py are built against the NumPy 1.x C-API, and NumPy 2.x breaks them. See [`docs/fenicsx_api_notes.md`](docs/fenicsx_api_notes.md) for the DOLFINx 0.10 API patterns used here.

---

## Documentation

- [`docs/approximations.md`](docs/approximations.md) — every modeling simplification with its scientific justification.
- [`docs/validation_report.md`](docs/validation_report.md) — GCI study, conservation diagnostics, literature comparison, known limitations.
- [`docs/fenicsx_api_notes.md`](docs/fenicsx_api_notes.md) — DOLFINx 0.10 API reference and solver/headless-rendering notes.

---

## License

Released under the [MIT License](LICENSE). © 2026 Abbas Ahmad.
