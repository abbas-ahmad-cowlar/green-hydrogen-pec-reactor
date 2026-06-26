"""
Phase 8: Validation and Benchmarking
========================================
Milestone 2 · 3D-Step 8

Validates the 3D simulation results through:
    1. Analytical operating-point consistency check (mesh-independent metrics)
    2. Cross-comparison with M1 (2D) baselines
    3. Literature benchmark comparison
    4. GCI mesh convergence study (mesh-DEPENDENT quantities via Phase 6)

GCI Mesh Convergence (Roache, 1997):
    Runs the Phase 6 coupled pipeline at 3 mesh levels (coarse, medium, fine).
    Extracts mesh-dependent quantities:
        - u_max: maximum velocity (from Stokes solve)
        - delta_T: peak temperature rise (from heat solve)
        - species c_max: peak species concentrations (from transport solve)
    Computes Grid Convergence Index (GCI):
        r = h_coarse / h_fine  (refinement ratio from element counts)
        p = ln|(f3-f2)/(f2-f1)| / ln(r)  (observed convergence order)
        GCI_fine = 1.25 * |ε| / (r^p - 1)  (grid convergence index)

    The GCI requires FEniCSx (DOLFINx) running on WSL2. If not available,
    this module skips GCI and reports only analytical consistency checks.

IMPORTANT NOTE ON MESH-INDEPENDENT vs MESH-DEPENDENT QUANTITIES:
    The electrochemistry operating point (η_F, STH, J_op) is computed from
    bulk Butler-Volmer on analytically-derived photocurrent. These metrics
    are entirely mesh-independent — no FEniCSx FEM solve is invoked.

    Genuine GCI mesh convergence applies ONLY to the FEM-solved quantities:
    velocity field (Phase 1), species transport (Phase 4), and temperature
    (Phase 5). These are the quantities that converge with mesh refinement.

Usage (WSL2):
    python3 milestone2/phase8_validation_3d.py

Output:
    results/plots/phase8_validation_3d.{png,pdf}
    results/data/phase8_validation_3d.npz
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from milestone2.phase2_light_3d import compute_photocurrent_map
from milestone2.phase3_electrochemistry_3d import compute_operating_point


# =============================================================================
# GCI Mesh Convergence (Roache 1997)
# =============================================================================
def _compute_gci(f_coarse, f_medium, f_fine, r):
    """
    Compute Grid Convergence Index per Roache (1997).

    Args:
        f_coarse: Quantity value on coarse mesh.
        f_medium: Quantity value on medium mesh.
        f_fine: Quantity value on fine mesh.
        r: Refinement ratio (h_coarse / h_fine).

    Returns:
        dict with p (convergence order), GCI_fine, epsilon values.
        Returns NaN values if convergence order cannot be determined.
    """
    Fs = 1.25  # Safety factor (Roache recommends 1.25 for 3+ grids)

    eps_21 = f_medium - f_coarse  # coarse → medium change
    eps_32 = f_fine - f_medium  # medium → fine change

    if abs(eps_32) < 1e-30 and abs(eps_21) < 1e-30:
        # No change at any level — quantity is mesh-independent
        return {
            "p": np.nan,
            "GCI_fine_pct": 0.0,
            "eps_21": eps_21,
            "eps_32": eps_32,
            "converged": True,
            "note": "mesh-independent (no change across levels)",
        }

    if abs(eps_32) < 1e-30:
        # Already converged at medium → fine
        return {
            "p": np.nan,
            "GCI_fine_pct": 0.0,
            "eps_21": eps_21,
            "eps_32": eps_32,
            "converged": True,
            "note": "converged (no change from medium to fine)",
        }

    ratio = eps_21 / eps_32
    if ratio <= 0:
        # Oscillatory convergence — p cannot be computed via Richardson
        return {
            "p": np.nan,
            "GCI_fine_pct": Fs * abs(eps_32) / max(abs(f_fine), 1e-30) * 100,
            "eps_21": eps_21,
            "eps_32": eps_32,
            "converged": False,
            "note": "oscillatory (p not computable)",
        }

    p = np.log(abs(ratio)) / np.log(r)

    # GCI on finest grid
    if abs(r**p - 1.0) > 1e-30:
        GCI_fine = Fs * abs(eps_32 / f_fine) / abs(r**p - 1.0) * 100
    else:
        GCI_fine = 0.0

    return {
        "p": p,
        "GCI_fine_pct": GCI_fine,
        "eps_21": eps_21,
        "eps_32": eps_32,
        "converged": GCI_fine < 5.0,  # <5% GCI is typically acceptable
        "note": "",
    }


def run_mesh_convergence(verbose: bool = True) -> dict:
    """
    Run genuine GCI mesh convergence study using the Phase 6 coupled pipeline.

    Executes the full coupled simulation (flow → light → electrochemistry →
    species → heat) at 3 mesh levels and computes GCI per Roache (1997)
    for mesh-dependent quantities.

    Mesh levels (from config_3d.py):
        coarse: lc_factor = 3.0
        medium: lc_factor = 2.0
        fine:   lc_factor = 1.0

    Extracted quantities (mesh-dependent):
        - u_max: maximum velocity [m/s]
        - delta_T: peak temperature rise [K]
        - c_max for each species [mol/m³]

    Requires FEniCSx (DOLFINx) on WSL2.

    Args:
        verbose: Print progress and results.

    Returns:
        dict with mesh convergence results and GCI values.
        Returns None if FEniCSx is not available.
    """
    # Check FEniCSx availability
    try:
        import dolfinx  # noqa: F401
    except ImportError:
        if verbose:
            print("=" * 60)
            print("Phase 8: GCI Mesh Convergence — SKIPPED")
            print("=" * 60)
            print("  FEniCSx not available. Run on WSL2 for GCI analysis.")
            print("  Only analytical consistency checks will be performed.")
        return None

    from milestone2.phase6_coupled_3d import run_coupled_3d

    if verbose:
        print("=" * 60)
        print("Phase 8: GCI Mesh Convergence Study")
        print("=" * 60)
        print("  Running Phase 6 coupled pipeline at 3 mesh levels...")
        print("  Mesh levels: coarse (lc=3.0), medium (lc=2.0), fine (lc=1.0)")
        print()

    # Define mesh levels — consistent with config_3d.py
    mesh_levels = [
        ("coarse", 3.0),
        ("medium", 2.0),
        ("fine", 1.0),
    ]

    level_results = {}
    t_start = time.time()

    for level_name, lc_factor in mesh_levels:
        if verbose:
            print(f"\n{'─'*40}")
            print(f"  Mesh level: {level_name} (lc_factor={lc_factor})")
            print(f"{'─'*40}")

        try:
            result = run_coupled_3d(
                lc_factor=lc_factor,
                V_applied=1.8,
                verbose=verbose,
            )
            level_results[level_name] = {
                "lc_factor": lc_factor,
                "elements": result["elements"],
                "nodes": result["nodes"],
                "u_max": result["flow"]["u_x_max"],
                "u_max_error": result["flow"]["u_max_error"],
                "delta_T": result["heat"]["delta_T"],
                "solver_method": result["flow"]["solver_method"],
                "eta_F": result["echem"]["eta_F"],
                "STH": result["echem"]["STH"],
                "species_ranges": result["species"]["species_ranges"],
                "all_positive": result["species"]["all_positive"],
                "solve_time": result["timings"]["total"],
            }
        except Exception as e:
            if verbose:
                print(f"  ⚠ {level_name} mesh failed: {e}")
            level_results[level_name] = None

    t_total = time.time() - t_start

    # Check that all 3 levels succeeded
    valid_levels = [k for k, v in level_results.items() if v is not None]
    if len(valid_levels) < 3:
        if verbose:
            print(f"\n  ⚠ Only {len(valid_levels)}/3 mesh levels succeeded.")
            print("  GCI computation requires all 3 levels. Skipping GCI.")
        return {
            "level_results": level_results,
            "gci": None,
            "total_time": t_total,
            "status": "incomplete",
        }

    # Extract values at each level in order (coarse, medium, fine)
    coarse = level_results["coarse"]
    medium = level_results["medium"]
    fine = level_results["fine"]

    # Refinement ratio: based on characteristic element size h ∝ N^(-1/3) for 3D
    N_c = coarse["elements"]
    N_m = medium["elements"]
    N_f = fine["elements"]
    # r = h_coarse / h_fine ≈ (N_fine / N_coarse)^(1/3)
    r = (N_f / N_c) ** (1.0 / 3.0)  # overall refinement ratio for GCI

    if verbose:
        print(f"\n{'═'*60}")
        print("GCI MESH CONVERGENCE RESULTS")
        print(f"{'═'*60}")
        print(f"  Total convergence study time: {t_total:.1f}s")
        print("\n  Mesh levels:")
        for level_name, lc in mesh_levels:
            lr = level_results[level_name]
            print(
                f"    {level_name:7s}: {lr['elements']:>7,} elements, "
                f"{lr['nodes']:>7,} nodes, "
                f"solver={lr['solver_method']}, "
                f"time={lr['solve_time']:.1f}s"
            )
        print(f"\n  Refinement ratio r = (N_fine/N_coarse)^(1/3) = {r:.3f}")

    # Compute GCI for each mesh-dependent quantity
    gci_quantities = {
        "u_max": ("u_max", "m/s", "Maximum velocity"),
        "delta_T": ("delta_T", "K", "Peak temperature rise"),
    }

    # Add species maxima
    from milestone2.phase4_species_3d import SPECIES_NAMES

    for sp in SPECIES_NAMES:
        key = f"c_{sp}_max"
        gci_quantities[key] = (None, "mol/m³", f"Max [{sp}]")

    gci_results = {}

    if verbose:
        print(
            f"\n  {'Quantity':<20} {'Coarse':>12} {'Medium':>12} {'Fine':>12} "
            f"{'p':>6} {'GCI(%)':>8} {'Status':>10}"
        )
        print(f"  {'─'*82}")

    for qty_name, (result_key, unit, description) in gci_quantities.items():
        if result_key is not None:
            f_c = coarse[result_key]
            f_m = medium[result_key]
            f_f = fine[result_key]
        else:
            # Species max — extract from species_ranges
            sp_name = qty_name.replace("c_", "").replace("_max", "")
            f_c = coarse["species_ranges"][sp_name][1]
            f_m = medium["species_ranges"][sp_name][1]
            f_f = fine["species_ranges"][sp_name][1]

        gci = _compute_gci(f_c, f_m, f_f, r)
        gci["values"] = (f_c, f_m, f_f)
        gci["unit"] = unit
        gci["description"] = description
        gci_results[qty_name] = gci

        if verbose:
            p_str = f"{gci['p']:.2f}" if np.isfinite(gci["p"]) else "N/A"
            status = "✓ CONV" if gci["converged"] else "⚠ CHECK"
            if gci["note"]:
                status = gci["note"][:10]
            print(
                f"  {description:<20} {f_c:>12.4e} {f_m:>12.4e} {f_f:>12.4e} "
                f"{p_str:>6} {gci['GCI_fine_pct']:>7.3f}% {status:>10}"
            )

    if verbose:
        # Summary
        n_converged = sum(1 for g in gci_results.values() if g["converged"])
        n_total = len(gci_results)
        print(
            f"\n  GCI Summary: {n_converged}/{n_total} quantities converged (GCI < 5%)"
        )

        # Note about mesh-independent quantities
        print("\n  Note: η_F, STH, J_op are mesh-INDEPENDENT (analytical).")
        print(f"    η_F: {fine['eta_F']*100:.2f}% (same at all mesh levels)")
        print(f"    STH: {fine['STH']:.4f}% (same at all mesh levels)")

    return {
        "level_results": level_results,
        "gci": gci_results,
        "refinement_ratio": r,
        "mesh_elements": (N_c, N_m, N_f),
        "total_time": t_total,
        "status": "complete",
    }


# =============================================================================
# Analytical Consistency Check
# =============================================================================
def run_analytical_consistency_check(verbose: bool = True) -> dict:
    """
    Verify self-consistency of the analytical operating-point model.

    These metrics are entirely mesh-independent (no FEniCSx FEM solve).
    GCI mesh convergence is handled separately by run_mesh_convergence().

    What this function DOES verify:
        - Operating point is physically reasonable
        - Charge balance holds (|j_HER| ≈ |j_anode|)
        - STH ≤ 100% and J_op ≤ J_ph
        - η_F consistent with CER competition physics

    Returns:
        dict with analytical consistency results.
    """
    if verbose:
        print("=" * 60)
        print("Phase 8: Analytical Operating-Point Consistency Check")
        print("=" * 60)
        print("  NOTE: These metrics are mesh-independent (no FEM solve).")

    light = compute_photocurrent_map(verbose=False)
    echem = compute_operating_point(light, V_applied=1.8, verbose=False)

    results = {
        "eta_F_pct": echem["eta_F"] * 100,
        "STH_pct": echem["STH"],
        "J_op": echem["J_op"],
        "J_ph": echem["J_ph"],
        "j_OER": echem["j_OER"],
        "j_CER": echem["j_CER"],
        "j_HER": echem["j_HER"],
    }

    # Physics sanity checks
    checks = {}
    checks["J_op_leq_J_ph"] = echem["J_op"] <= abs(echem["J_ph"]) + 1e-10
    checks["STH_leq_100"] = echem["STH"] <= 100.0
    checks["eta_F_in_range"] = 0.0 <= echem["eta_F"] <= 1.0

    # Charge balance check (from WP2)
    j_anode = echem["j_OER"] + echem["j_CER"]
    if echem["J_op"] > 1e-10:
        charge_imbalance = abs(abs(echem["j_HER"]) - j_anode) / echem["J_op"]
        checks["charge_balanced"] = charge_imbalance < 0.01
    else:
        charge_imbalance = 0.0
        checks["charge_balanced"] = True

    results["checks"] = checks
    results["charge_imbalance"] = charge_imbalance

    if verbose:
        print("\n  Operating point (V_applied = 1.8 V):")
        print(f"    J_op:    {echem['J_op']:.4e} A/m² ({echem['J_op']/10:.4f} mA/cm²)")
        print(f"    J_ph:    {echem['J_ph']:.4e} A/m²")
        print(f"    j_OER:   {echem['j_OER']:.4e} A/m²")
        print(f"    j_CER:   {echem['j_CER']:.4e} A/m²")
        print(f"    j_HER:   {echem['j_HER']:.4e} A/m²")
        print(f"    η_F:     {echem['eta_F']*100:.2f}%")
        print(f"    STH:     {echem['STH']:.4f}%")

        print("\n  Consistency checks:")
        for check, passed in checks.items():
            print(f"    {check:25s}: {'PASS' if passed else 'FAIL'}")

        all_pass = all(checks.values())
        print(f"\n  Overall: {'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED'}")

    return results


# =============================================================================
# Cross-Validation with M1 Baselines
# =============================================================================
def validate_against_m1(verbose: bool = True) -> dict:
    """
    Compare 3D analytical operating-point results with M1 2D baselines.

    Only compares metrics that are ACTUALLY COMPUTED by both M1 and M2.
    ΔT is NOT compared here because it requires `solve_heat_3d()` which
    is a FEniCSx solve not invoked by this validation path.

    M1 validated values (from step outputs):
        Echem:   η_F ≈ 1.24% (CER competition)
        STH:    ~0.037% (Step 4, using E_thermo=1.23V)

    M2 values (from Phase 3, using E_thermoneutral=1.48V):
        Echem:   η_F ≈ 1.24%
        STH:    ~0.0535%

    Note: STH differs between M1 and M2 because M1 uses E_thermo=1.23V
    while M2 uses E_thermoneutral=1.48V (see Finding M1 in audit report).

    Returns:
        dict with comparison table.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Phase 8: Cross-Validation with M1 Baselines")
        print("=" * 60)

    light = compute_photocurrent_map(verbose=False)
    echem = compute_operating_point(light, V_applied=1.8, verbose=False)

    # M1 baseline values (from verified step outputs)
    m1_baselines = {
        "η_F (%)": 1.24,  # Step 3/7 Faradaic efficiency
        "STH_1.23V (%)": 0.037,  # Step 4 STH (using E_thermo=1.23V)
    }

    # M2 values — ACTUALLY COMPUTED, not hardcoded
    # Note: M2 STH uses E_thermoneutral=1.48V, so we also compute M2 STH
    # at 1.23V for a fair comparison
    j_OER_op = echem["j_OER"]
    P_solar = 1000.0  # W/m² (AM1.5G)
    STH_1_23V = j_OER_op * 1.23 / max(P_solar, 1e-20) * 100  # Comparable to M1

    m3d_values = {
        "η_F (%)": echem["eta_F"] * 100,
        "STH_1.23V (%)": STH_1_23V,
    }

    comparison = {}
    if verbose:
        print(f"\n  {'Metric':<20} {'M1 (2D)':<12} {'M2 (3D)':<12} {'Match':<8}")
        print(f"  {'─'*52}")

    for metric in m1_baselines:
        m1_val = m1_baselines[metric]
        m3d_val = m3d_values[metric]
        rel_err = abs(m3d_val - m1_val) / max(abs(m1_val), 1e-20) * 100
        match = "✓" if rel_err < 50 else "⚠"  # 50% tolerance for 2D→3D

        comparison[metric] = {
            "m1": m1_val,
            "m3d": m3d_val,
            "rel_err": rel_err,
            "match": match,
        }

        if verbose:
            print(
                f"  {metric:<20} {m1_val:<12.4f} {m3d_val:<12.4f} {match:<8} "
                f"({rel_err:.1f}%)"
            )

    if verbose:
        print("\n  Note: ΔT comparison omitted — requires FEniCSx solve_heat_3d().")
        print("  Note: STH computed at E=1.23V for fair M1 comparison.")
        print(f"  M2 STH at E=1.48V (thermoneutral): {echem['STH']:.4f}%")

    return comparison


# =============================================================================
# Literature Benchmarks
# =============================================================================
def literature_comparison(verbose: bool = True) -> dict:
    """
    Compare against published PEC simulation data.

    References:
        - Ahmed, M., & Dincer, I. (2019). Int. J. Hydrogen Energy, 44(5), 2474–2507.
          https://doi.org/10.1016/j.ijhydene.2018.12.037
        - Pérez Torres, A. F., et al. (2025). Energy & Fuels, 39, 12716–12730.
          https://doi.org/10.1021/acs.energyfuels.5c01590
        - Holmes-Gentle, I., et al. (2023). Nature Energy, 8, 586–596.
          https://doi.org/10.1038/s41560-023-01247-2

    Returns:
        dict with comparison table.
    """
    if verbose:
        print("\n" + "=" * 60)
        print("Phase 8: Literature Comparison")
        print("=" * 60)

    light = compute_photocurrent_map(verbose=False)
    echem = compute_operating_point(light, verbose=False)

    our_sth = echem["STH"]

    benchmarks = [
        ("Ahmed & Dincer (2019)", "BiVO₄ tandem", 3.7, "Tandem cell"),
        ("Torres et al. (2025)", "InGaN single", 0.5, "Similar material"),
        ("Holmes-Gentle (2023)", "Scale-up est.", 10.0, "Best-case target"),
        ("This work", "InGaN/seawater", our_sth, "Single junction"),
    ]

    if verbose:
        print(f"\n  {'Reference':<25} {'System':<15} {'STH (%)':<10} " f"{'Notes'}")
        print(f"  {'─'*65}")
        for ref, sys_name, sth, notes in benchmarks:
            print(f"  {ref:<25} {sys_name:<15} {sth:<10.3f} {notes}")

    return {"benchmarks": benchmarks, "our_STH": our_sth}


# =============================================================================
# Visualization
# =============================================================================
def plot_results(
    consistency, m1_comparison, lit_comparison, mesh_convergence=None, verbose=True
):
    """Generate Phase 8 validation plots.

    Panels:
        1. M1 vs M2 comparison (bar chart)
        2. Literature comparison (horizontal bar chart)
        3. GCI mesh convergence (if available) — values vs mesh size
    """
    from milestone2.utils_3d import setup_plotting, save_figure, ensure_dirs

    setup_plotting()
    ensure_dirs()

    has_gci = (
        mesh_convergence is not None
        and mesh_convergence.get("status") == "complete"
        and mesh_convergence.get("gci") is not None
    )

    if has_gci:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ax_m1, ax_lit = axes[0, 0], axes[0, 1]
        ax_gci1, ax_gci2 = axes[1, 0], axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_m1, ax_lit = axes[0], axes[1]

    # ---- 1: M1 vs M2 comparison ----
    metrics = list(m1_comparison.keys())
    m1_vals = [m1_comparison[m]["m1"] for m in metrics]
    m3d_vals = [m1_comparison[m]["m3d"] for m in metrics]

    x_pos = np.arange(len(metrics))
    ax_m1.bar(
        x_pos - 0.2, m1_vals, 0.4, label="M1 (2D)", color="#2E86AB", edgecolor="black"
    )
    ax_m1.bar(
        x_pos + 0.2, m3d_vals, 0.4, label="M2 (3D)", color="#E76F51", edgecolor="black"
    )
    ax_m1.set_xticks(x_pos)
    ax_m1.set_xticklabels(metrics, rotation=15)
    ax_m1.set_ylabel("Value")
    ax_m1.set_title(
        "M1 (2D) vs M2 (3D) Comparison\n(computed values only, no hardcoded)"
    )
    ax_m1.legend()

    # ---- 2: Literature comparison ----
    refs = [b[0] for b in lit_comparison["benchmarks"]]
    sth_vals = [b[2] for b in lit_comparison["benchmarks"]]
    colors = ["#2A9D8F", "#E9C46A", "#F4A261", "#C73E1D"]
    ax_lit.barh(refs, sth_vals, color=colors, edgecolor="black")
    ax_lit.set_xlabel("STH (%)")
    ax_lit.set_title("Literature Comparison")

    # ---- 3 & 4: GCI mesh convergence (if available) ----
    if has_gci:
        gci = mesh_convergence["gci"]
        elements = mesh_convergence["mesh_elements"]

        # Panel 3: u_max and delta_T convergence
        if "u_max" in gci:
            u_vals = gci["u_max"]["values"]
            ax_gci1.plot(
                elements,
                [v * 1e3 for v in u_vals],
                "o-",
                color="#2E86AB",
                linewidth=2,
                markersize=8,
                label=f"u_max (GCI={gci['u_max']['GCI_fine_pct']:.2f}%)",
            )
        if "delta_T" in gci:
            ax_gci1_t = ax_gci1.twinx()
            dt_vals = gci["delta_T"]["values"]
            ax_gci1_t.plot(
                elements,
                [v * 1e3 for v in dt_vals],
                "s--",
                color="#E76F51",
                linewidth=2,
                markersize=8,
                label=f"ΔT (GCI={gci['delta_T']['GCI_fine_pct']:.2f}%)",
            )
            ax_gci1_t.set_ylabel("ΔT (mK)", color="#E76F51")
            ax_gci1_t.tick_params(axis="y", labelcolor="#E76F51")
            ax_gci1_t.legend(loc="upper right")

        ax_gci1.set_xlabel("Number of elements")
        ax_gci1.set_ylabel("u_max (mm/s)", color="#2E86AB")
        ax_gci1.tick_params(axis="y", labelcolor="#2E86AB")
        ax_gci1.set_title("Mesh Convergence: Velocity & Temperature")
        ax_gci1.legend(loc="upper left")
        ax_gci1.set_xscale("log")

        # Panel 4: GCI summary bar chart
        qty_names = []
        gci_vals = []
        gci_colors = []
        for name, g in gci.items():
            qty_names.append(g["description"][:12])
            gci_vals.append(g["GCI_fine_pct"])
            gci_colors.append("#2A9D8F" if g["converged"] else "#E76F51")

        y_pos = np.arange(len(qty_names))
        ax_gci2.barh(y_pos, gci_vals, color=gci_colors, edgecolor="black")
        ax_gci2.set_yticks(y_pos)
        ax_gci2.set_yticklabels(qty_names, fontsize=9)
        ax_gci2.set_xlabel("GCI (%)")
        ax_gci2.set_title("Grid Convergence Index (Roache 1997)")
        ax_gci2.axvline(
            x=5.0, color="red", linestyle="--", alpha=0.5, label="5% threshold"
        )
        ax_gci2.legend()

    suptitle = "3D PEC Reactor — Validation & Benchmarking"
    if has_gci:
        suptitle += "\n(GCI mesh convergence included)"
    else:
        suptitle += "\n(GCI mesh convergence: requires FEniCSx)"

    fig.suptitle(suptitle, fontsize=13, y=1.04)
    fig.tight_layout()
    save_figure(fig, "phase8_validation_3d")
    plt.close("all")

    if verbose:
        print("  ✓ Phase 8 validation plots saved.")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    from milestone2.utils_3d import save_data

    print()

    # ---- Analytical checks (always run, no FEniCSx needed) ----
    consistency = run_analytical_consistency_check(verbose=True)
    m1_comp = validate_against_m1(verbose=True)
    lit_comp = literature_comparison(verbose=True)

    # ---- GCI mesh convergence (requires FEniCSx) ----
    mesh_conv = run_mesh_convergence(verbose=True)

    # ---- Plots ----
    plot_results(
        consistency, m1_comp, lit_comp, mesh_convergence=mesh_conv, verbose=True
    )

    # ---- Save data ----
    save_arrays = {
        "our_STH": np.array([lit_comp["our_STH"]]),
        "J_op": np.array([consistency["J_op"]]),
        "J_ph": np.array([consistency["J_ph"]]),
        "eta_F_pct": np.array([consistency["eta_F_pct"]]),
        "STH_pct": np.array([consistency["STH_pct"]]),
        "charge_imbalance": np.array([consistency["charge_imbalance"]]),
    }

    if mesh_conv is not None and mesh_conv.get("gci") is not None:
        # Save GCI results
        for qty_name, gci_data in mesh_conv["gci"].items():
            save_arrays[f"gci_{qty_name}_p"] = np.array([gci_data["p"]])
            save_arrays[f"gci_{qty_name}_pct"] = np.array([gci_data["GCI_fine_pct"]])
            save_arrays[f"gci_{qty_name}_values"] = np.array(gci_data["values"])
        save_arrays["mesh_elements"] = np.array(mesh_conv["mesh_elements"])
        save_arrays["refinement_ratio"] = np.array([mesh_conv["refinement_ratio"]])

    save_data("phase8_validation_3d", **save_arrays)

    print("\n" + "=" * 60)
    print("Phase 8 Complete! Validation and benchmarking done.")
    print("  Analytical consistency check: done")
    print("  M1 cross-validation: done (computed values only, no hardcoded ΔT)")
    print("  Literature comparison: done")
    if mesh_conv is not None and mesh_conv.get("status") == "complete":
        n_conv = sum(1 for g in mesh_conv["gci"].values() if g["converged"])
        n_tot = len(mesh_conv["gci"])
        print(f"  GCI mesh convergence: done ({n_conv}/{n_tot} quantities converged)")
        print(f"  Total convergence study time: {mesh_conv['total_time']:.1f}s")
    else:
        status = (
            "skipped (FEniCSx not available)" if mesh_conv is None else "incomplete"
        )
        print(f"  GCI mesh convergence: {status}")
    print("=" * 60)
