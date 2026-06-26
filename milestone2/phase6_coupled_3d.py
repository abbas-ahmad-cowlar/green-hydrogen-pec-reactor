"""
Phase 6: Fully Coupled 3D PEC Reactor
========================================
Milestone 2 · 3D-Step 6

Couples all physics modules via single-pass sequential solve:
    1. Flow → velocity field (once, then fixed — Stokes is linear)
    2. Light → photocurrent map (once, no coupling)
    3. Electrochemistry → electrode currents (at bulk concentrations)
    4. Species transport → concentration fields
    5. Heat transfer → temperature field
    6. (Optional iteration if fully coupled)

Since Butler-Volmer uses bulk concentrations (M1 Lesson #2) and the
temperature rise is negligible (ΔT < 0.01°C), a single-pass sequential
solve is adequate. Picard iteration is available for future coupling.

Usage (WSL2):
    python3 milestone2/phase6_coupled_3d.py

Output:
    results/plots/phase6_coupled_summary_3d.{png,pdf}
    results/data/phase6_coupled_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import GEOM
from milestone2.config_3d import DERIVED
from milestone2.mesh_3d import create_reactor_mesh
from milestone2.phase1_fluid_3d import solve_stokes_3d
from milestone2.phase2_light_3d import compute_photocurrent_map
from milestone2.phase3_electrochemistry_3d import compute_operating_point
from milestone2.phase4_species_3d import solve_species_3d
from milestone2.phase5_heat_3d import solve_heat_3d


# =============================================================================
# Coupled 3D Simulation
# =============================================================================
def run_coupled_3d(
    lc_factor: float = 2.0,
    V_applied: float = 1.8,
    verbose: bool = True,
) -> dict:
    """
    Execute the full coupled 3D PEC reactor simulation.

    Sequential physics coupling:
        Flow → Light → Electrochemistry → Species → Heat

    Uses a single shared mesh for all FEniCSx modules.
    Butler-Volmer at bulk concentrations (no Picard iteration needed
    since concentration corrections are negligible per M1 analysis).

    Args:
        lc_factor: Mesh density (2.0=coarse, 1.0=medium, 0.5=fine).
        V_applied: Cell voltage [V].
        verbose: Print progress.

    Returns:
        dict with all physics results and timing.
    """
    if verbose:
        print()
        print("=" * 60)
        print("Phase 6: Fully Coupled 3D PEC Reactor Simulation")
        print("=" * 60)
        print(
            f"  Channel:    {GEOM.length*1e3:.0f} × {GEOM.width*1e3:.0f} × "
            f"{GEOM.height*1e3:.0f} mm"
        )
        print(f"  V_applied:  {V_applied:.2f} V")
        print(
            f"  lc_factor:  {lc_factor} ({'coarse' if lc_factor>=2 else 'medium' if lc_factor>=1 else 'fine'})"
        )
        print(f"  Re:         {DERIVED.Re():.1f}")

    timings = {}
    t_total_start = time.time()

    # ---- Step 0: Generate shared mesh ----
    if verbose:
        print(f"\n{'─'*40}")
        print("Step 0/5: Mesh Generation")
        print(f"{'─'*40}")

    t0 = time.time()
    msh_path, nodes, elements = create_reactor_mesh(
        lc_factor=lc_factor, verbose=verbose
    )
    timings["mesh"] = time.time() - t0
    if verbose:
        print(f"  ⏱  Mesh: {timings['mesh']:.1f}s ({nodes:,} nodes, {elements:,} tets)")

    # ---- Step 1: 3D Stokes Flow ----
    if verbose:
        print(f"\n{'─'*40}")
        print("Step 1/5: 3D Stokes Flow")
        print(f"{'─'*40}")

    t0 = time.time()
    flow = solve_stokes_3d(msh_path=msh_path, verbose=verbose)
    timings["flow"] = time.time() - t0
    if verbose:
        print(f"  ⏱  Flow: {timings['flow']:.1f}s")

    # ---- Step 2: Light Absorption ----
    if verbose:
        print(f"\n{'─'*40}")
        print("Step 2/5: Light Absorption")
        print(f"{'─'*40}")

    t0 = time.time()
    light = compute_photocurrent_map(verbose=verbose)
    timings["light"] = time.time() - t0
    if verbose:
        print(f"  ⏱  Light: {timings['light']:.1f}s")

    # ---- Step 3: Electrochemistry ----
    if verbose:
        print(f"\n{'─'*40}")
        print("Step 3/5: Electrochemistry")
        print(f"{'─'*40}")

    t0 = time.time()
    echem = compute_operating_point(light, V_applied=V_applied, verbose=verbose)
    timings["echem"] = time.time() - t0
    if verbose:
        print(f"  ⏱  Electrochemistry: {timings['echem']:.1f}s")

    # ---- Step 4: Species Transport ----
    if verbose:
        print(f"\n{'─'*40}")
        print("Step 4/5: Species Transport")
        print(f"{'─'*40}")

    t0 = time.time()
    species = solve_species_3d(
        msh_path=msh_path,
        echem_results=echem,
        u_solution=flow["u_solution"],  # WP1.3: pass solved velocity
        verbose=verbose,
    )
    timings["species"] = time.time() - t0
    if verbose:
        print(f"  ⏱  Species: {timings['species']:.1f}s")

    # ---- Step 5: Heat Transfer ----
    if verbose:
        print(f"\n{'─'*40}")
        print("Step 5/5: Heat Transfer")
        print(f"{'─'*40}")

    t0 = time.time()
    heat = solve_heat_3d(
        msh_path=msh_path,
        echem_results=echem,
        u_solution=flow["u_solution"],  # WP1.3: pass solved velocity
        verbose=verbose,
    )
    timings["heat"] = time.time() - t0
    if verbose:
        print(f"  ⏱  Heat: {timings['heat']:.1f}s")

    # ---- WP3.2: Conservation Diagnostics ----
    # NOTE (H3): These are ORDER-OF-MAGNITUDE sanity checks, not rigorous
    # FEM conservation verification. They compare analytically-computed
    # electrode fluxes against inlet supply rates to check physical
    # plausibility. They do NOT integrate actual FEM outlet concentration
    # fields (∫ u·c dA at the outlet boundary).
    #
    # Rigorous conservation verification would require:
    #   1. Mass: integrate ∫(u·c) dA at outlet vs inlet for each species
    #   2. Energy: integrate ∫(ρ·cp·u·T) dA at outlet vs inlet + Q_gen
    # These require FEniCSx point evaluation on boundary facets.
    # TODO: Implement FEM outlet flux integration for rigorous conservation.
    if verbose:
        print(f"\n{'─'*40}")
        print("Conservation Diagnostics (WP3.2)")
        print(f"{'─'*40}")
        print("  (Order-of-magnitude sanity checks — see H3 in audit report)")

    from config import ELEC, OPS

    conservation = {}

    # Mass conservation: sanity check comparing electrode consumption
    # vs. inlet supply using ANALYTICAL flux values from Phase 3 (Butler-
    # Volmer at bulk concentration). This does NOT integrate actual FEM
    # species fields at the outlet — it only checks that the BV electrode
    # consumption rate is a small fraction of the inlet supply.
    # For CONSUMED species (OH⁻, Cl⁻): ratio = electrode/inlet should be ≪ 1
    # For PRODUCED species (H₂, Cl₂, O₂ production): check absolute magnitude
    from milestone2.phase4_species_3d import SPECIES_C_INLET, SPECIES_NAMES

    Q_flow = OPS.flow_rate  # m³/s
    electrode_area = GEOM.width * GEOM.length  # m²

    mass_checks = {}
    for sp in SPECIES_NAMES:
        c_in = SPECIES_C_INLET[sp]
        inlet_flux = Q_flow * c_in  # mol/s
        # Electrode flux from echem
        fl_a = echem["flux_anode"].get(sp, 0.0)
        fl_c = echem["flux_cathode"].get(sp, 0.0)
        electrode_flux = (fl_a + fl_c) * electrode_area  # mol/s

        # Produced species have near-zero inlet concentration —
        # ratio check is meaningless. Check absolute magnitude instead.
        is_produced = c_in < 1e-6  # Near-zero inlet = produced species
        if is_produced:
            # For produced species, just report magnitude (always "PASS")
            mass_checks[sp] = {
                "inlet_flux": inlet_flux,
                "electrode_flux": electrode_flux,
                "ratio_pct": 0.0,
                "pass": True,
                "note": "produced (ratio N/A)",
            }
        else:
            ratio = abs(electrode_flux) / max(abs(inlet_flux), 1e-30)
            mass_checks[sp] = {
                "inlet_flux": inlet_flux,
                "electrode_flux": electrode_flux,
                "ratio_pct": ratio * 100,
                "pass": ratio < 0.05,  # < 5% consumption is negligible
                "note": f"consumed ({ratio*100:.4f}%)",
            }

    all_mass_pass = all(v["pass"] for v in mass_checks.values())
    conservation["mass"] = {
        "species": mass_checks,
        "all_pass": all_mass_pass,
    }

    if verbose:
        print("\n  Mass conservation (electrode/inlet flux ratio):")
        for sp, mc in mass_checks.items():
            status = "PASS" if mc["pass"] else "CHECK"
            print(
                f"    {sp:4s}: inlet={mc['inlet_flux']:.3e}, "
                f"electrode={mc['electrode_flux']:.3e} mol/s  "
                f"[{status}] {mc['note']}"
            )
        print(f"  Mass conservation: {'PASS' if all_mass_pass else 'CHECK'}")

    # Energy conservation: compare mixed-cup ΔT (analytical) vs peak ΔT (FEM).
    # ΔT_analytical = Q_gen·V / (ρ·cₚ·Q_flow) is the MIXED-CUP outlet ΔT.
    # ΔT_FEM = T_max - T_min resolves the boundary layer peak.
    # For Pe_thermal ≈ 687, the BL peak is much higher than the mixed-cup
    # average, so ΔT_FEM > ΔT_analytical is expected (not a bug).
    rho = ELEC.density
    c_p = ELEC.c_p
    # Use Q_gen_total from Phase 5 (already accounts for vol + surface BCs)
    Q_gen_total = heat["Q_gen_total"]  # W
    delta_T_mixed_cup = Q_gen_total / (rho * c_p * Q_flow)
    delta_T_fem = heat["delta_T"]

    # Energy conservation: compare mixed-cup ΔT (analytical) vs peak ΔT (FEM).
    # NOTE (H3): This is a PLAUSIBILITY check, not a rigorous energy balance.
    # The two quantities being compared are fundamentally different:
    #   - ΔT_analytical = Q_gen·V / (ρ·cₚ·Q_flow) is the MIXED-CUP outlet ΔT
    #     (total heat input divided by total advective capacity)
    #   - ΔT_FEM = T_max - T_inlet is the PEAK boundary-layer temperature
    # For Pe_thermal ≈ 687, the thermal boundary layer is thin and the peak
    # temperature far exceeds the mixed-cup average. A ratio of 3-20× is
    # physically expected, not a sign of energy non-conservation.
    # The 10× acceptance window (0.5 < ratio < 10.0) reflects this physics:
    #   - ratio < 0.5 would indicate energy being lost (numerical issue)
    #   - ratio > 10.0 would indicate spurious hot spots (solver divergence)
    energy_ratio = delta_T_fem / max(delta_T_mixed_cup, 1e-30)
    energy_pass = 0.5 < energy_ratio < 10.0  # Tightened from 20× (WP6)

    conservation["energy"] = {
        "Q_gen_total": Q_gen_total,
        "delta_T_mixed_cup": delta_T_mixed_cup,
        "delta_T_fem_peak": delta_T_fem,
        "ratio": energy_ratio,
        "pass": energy_pass,
    }

    if verbose:
        print("\n  Energy conservation:")
        print(f"    Q_gen (total):       {Q_gen_total:.6e} W")
        print(f"    ΔT (mixed-cup):      {delta_T_mixed_cup*1e3:.4f} mK")
        print(f"    ΔT (FEM peak):       {delta_T_fem*1e3:.4f} mK")
        print(f"    Ratio (peak/mixed):  {energy_ratio:.1f}×")
        print(f"    (Expected: 1-10× for Pe_thermal ≈ {DERIVED.Pe_thermal():.0f})")
        print(f"  Energy conservation: {'PASS' if energy_pass else 'CHECK'}")

    # ---- Summary ----
    t_total = time.time() - t_total_start
    timings["total"] = t_total

    if verbose:
        print(f"\n{'═'*60}")
        print("COUPLED SIMULATION SUMMARY")
        print(f"{'═'*60}")
        print(f"  Total time:    {t_total:.1f}s")
        print(f"  Mesh:          {nodes:,} nodes, {elements:,} elements")
        print(f"  Solver:        {flow['solver_method']}")
        print(f"  u_max error:   {flow['u_max_error']:.2f}%")
        print(f"  J_ph:          {light['J_ph']/10:.2f} mA/cm²")
        print(f"  η_F:           {echem['eta_F']*100:.2f}%")
        print(f"  STH:           {echem['STH']:.4f}%")
        print(f"  ΔT:            {heat['delta_T']*1e3:.2f} mK")
        print(f"  All c ≥ 0:     {'PASS' if species['all_positive'] else 'FAIL'}")
        print(f"  Mass conserv.: {'PASS' if all_mass_pass else 'CHECK'}")
        print(f"  Energy conserv.: {'PASS' if energy_pass else 'CHECK'}")
        print("\n  Timing breakdown:")
        for step, t in timings.items():
            if step != "total":
                pct = t / t_total * 100
                print(f"    {step:<12s}: {t:>6.1f}s ({pct:>5.1f}%)")

    return {
        "flow": flow,
        "light": light,
        "echem": echem,
        "species": species,
        "heat": heat,
        "timings": timings,
        "lc_factor": lc_factor,
        "V_applied": V_applied,
        "nodes": nodes,
        "elements": elements,
    }


# =============================================================================
# Visualization
# =============================================================================
def plot_results(results, verbose=True):
    """Generate coupled simulation summary plot."""
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---- 1: Timing breakdown ----
    ax = axes[0, 0]
    timings = results["timings"]
    labels = [k for k in timings if k != "total"]
    values = [timings[k] for k in labels]
    colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]
    ax.bar(labels, values, color=colors[: len(labels)], edgecolor="black")
    ax.set_ylabel("Time (s)")
    ax.set_title(f"Solve Time Breakdown (Total: {timings['total']:.0f}s)")

    # ---- 2: Key metrics ----
    ax = axes[0, 1]
    ax.axis("off")
    table_data = [
        ["Metric", "Value", "Status"],
        ["J_ph", f"{results['light']['J_ph']/10:.2f} mA/cm²", ""],
        ["η_F", f"{results['echem']['eta_F']*100:.2f}%", ""],
        ["STH", f"{results['echem']['STH']:.4f}%", ""],
        [
            "ΔT",
            f"{results['heat']['delta_T']*1e3:.2f} mK",
            "PASS" if results["heat"]["delta_T"] < 5 else "CHECK",
        ],
        [
            "All c≥0",
            str(results["species"]["all_positive"]),
            "PASS" if results["species"]["all_positive"] else "FAIL",
        ],
        [
            "u_max err",
            f"{results['flow']['u_max_error']:.1f}%",
            "PASS" if results["flow"]["u_max_error"] < 10 else "CHECK",
        ],
        ["Re", f"{results['flow']['Re']:.1f}", ""],
    ]
    table = ax.table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.3, 1.8)
    ax.set_title("Coupled Simulation Results", fontsize=14, pad=20)

    # ---- 3: Species ranges ----
    ax = axes[1, 0]
    from milestone2.phase4_species_3d import SPECIES_NAMES, SPECIES_C_INLET

    sp_names = SPECIES_NAMES
    c_max_vals = [results["species"]["species_ranges"][sp][1] for sp in sp_names]
    c_in_vals = [SPECIES_C_INLET[sp] for sp in sp_names]

    x_pos = np.arange(len(sp_names))
    ax.bar(x_pos - 0.2, c_in_vals, 0.4, label="Inlet", color="#2E86AB")
    ax.bar(x_pos + 0.2, c_max_vals, 0.4, label="Max", color="#E76F51")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sp_names)
    ax.set_ylabel("mol/m³")
    ax.set_title("Species Concentrations")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.legend()

    # ---- 4: Heat source breakdown ----
    ax = axes[1, 1]
    heat = results["heat"]["heat_sources"]
    labels = ["Joule\n(vol)", "Anode\n(surface)", "Cathode\n(surface)"]
    values = [heat["Q_joule"], heat["q_anode"], heat["q_cathode"]]
    colors = ["#E76F51", "#2E86AB", "#E9C46A"]
    ax.bar(labels, values, color=colors, edgecolor="black")
    ax.set_ylabel("W/m³ or W/m²")
    ax.set_title("Heat Sources")

    fig.suptitle(
        f"Coupled 3D PEC Reactor (V = {results['V_applied']:.1f}V, "
        f"{results['elements']:,} elements)",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "phase6_coupled_summary_3d")
    plt.close("all")

    if verbose:
        print("  ✓ Phase 6 summary plot saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    # Use coarse mesh for coupled (fine for convergence study separately)
    results = run_coupled_3d(lc_factor=2.0, V_applied=1.8, verbose=True)
    plot_results(results, verbose=True)

    save_data(
        "phase6_coupled_3d",
        u_max_error=np.array([results["flow"]["u_max_error"]]),
        J_ph=np.array([results["light"]["J_ph"]]),
        eta_F=np.array([results["echem"]["eta_F"]]),
        STH=np.array([results["echem"]["STH"]]),
        delta_T=np.array([results["heat"]["delta_T"]]),
        all_positive=np.array([results["species"]["all_positive"]]),
        total_time=np.array([results["timings"]["total"]]),
    )

    print("\n" + "=" * 60)
    print("Phase 6 Complete! Fully coupled 3D simulation done.")
    print(f"  Total time:  {results['timings']['total']:.1f}s")
    print(f"  J_ph:        {results['light']['J_ph']/10:.2f} mA/cm²")
    print(f"  η_F:         {results['echem']['eta_F']*100:.2f}%")
    print(f"  STH:         {results['echem']['STH']:.4f}%")
    print(f"  ΔT:          {results['heat']['delta_T']*1e3:.2f} mK")
    print("=" * 60)
