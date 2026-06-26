# XDMF Export Files

These files can be opened in ParaView 5.11+ for interactive 3D exploration.

## Opening in ParaView

1. Open ParaView
2. File → Open → select any `.xdmf` file
3. Click 'Apply' in the Properties panel
4. Use the Coloring dropdown to select the field

## Files

- `phase1_velocity_*.xdmf` — 3D velocity field (P2 vector)
- `phase1_pressure_*.xdmf` — Pressure field (P1 scalar)
- `phase5_temperature_*.xdmf` — Temperature field
- `phase4_*_*.xdmf` — Species concentration fields (OH, Cl, O2, H2, Cl2)

Each `.xdmf` file is paired with an `.h5` file containing the data.
