#!/usr/bin/env python3
"""
Comprehensive PEC Reactor Simulation — Full Pipeline
=====================================================
Runs the complete M1 + M2 + M3 simulation pipeline:

  M1  — Milestone 1 (Steps 1-8): 1D + 2D physics modules
  M2  — Milestone 2 (Phases 0-8): 3D FEniCSx coupled simulation
        Includes GCI mesh convergence and fine-mesh publication run
  M3  — Milestone 3: Scale-up projections (unit cell → Kenya plant)

Before each run, existing results are archived into a timestamped
subdirectory (results/archive/<YYYYMMDD_HHMMSS>/) so that previous
runs are never overwritten and can be compared.

Estimated runtime: 2-6 hours depending on hardware (WSL2/MUMPS).

Usage:
    export PYTHONPATH=/path/to/green-hydrogen-pec-reactor
    python3 scripts/run_all_pipelines.py 2>&1 | tee pipeline.log
"""

import sys
import time
import json
import shutil
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Output directories
RESULTS_DIR = PROJECT_ROOT / "results"
RUN_DIR = RESULTS_DIR / "overnight"
RUN_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = RUN_DIR / "overnight_results.json"


# =============================================================================
# Archive previous results before running
# =============================================================================
def archive_existing_results():
    """
    Snapshot current results into results/archive/<timestamp>/.

    Copies results/data/, results/plots/, and results/overnight/
    into a timestamped archive folder so that previous runs are
    preserved for comparison. Only archives if results exist.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_root = RESULTS_DIR / "archive" / ts

    dirs_to_archive = [
        RESULTS_DIR / "data",
        RESULTS_DIR / "plots",
        RESULTS_DIR / "overnight",
    ]

    # Only archive if there are actual result files
    has_results = any(
        d.exists() and any(d.iterdir()) for d in dirs_to_archive
    )
    if not has_results:
        log("  No existing results to archive — skipping.")
        return None

    archive_root.mkdir(parents=True, exist_ok=True)
    for src_dir in dirs_to_archive:
        if src_dir.exists() and any(src_dir.iterdir()):
            dst = archive_root / src_dir.name
            shutil.copytree(src_dir, dst)
            n_files = sum(1 for _ in dst.rglob("*") if _.is_file())
            log(f"  Archived {src_dir.name}/ → archive/{ts}/{src_dir.name}/ ({n_files} files)")

    log(f"  Archive complete: results/archive/{ts}/")
    return archive_root


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{timestamp()}] {msg}", flush=True)


def save_results(results_dict):
    """Save results as JSON (numpy-safe)."""

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(x) for x in obj]
        # Skip non-serializable objects (FEniCSx functions, etc.)
        try:
            json.dumps(obj)
            return obj
        except (TypeError, ValueError):
            return str(type(obj).__name__)

    converted = convert(results_dict)
    with open(LOG_FILE, "w") as f:
        json.dump(converted, f, indent=2)
    log(f"Results saved to {LOG_FILE}")


# =============================================================================
# STEP 0: Pre-flight checks
# =============================================================================
def step0_preflight():
    """Verify all imports work before starting long runs."""
    log("=" * 70)
    log("STEP 0: Pre-flight checks")
    log("=" * 70)

    checks = {}

    try:
        import dolfinx  # noqa: F401 (testing availability)

        checks["dolfinx"] = dolfinx.__version__
        log(f"  FEniCSx: {dolfinx.__version__}")
    except ImportError as e:
        log(f"  FATAL: FEniCSx not available: {e}")
        sys.exit(1)

    try:
        import gmsh  # noqa: F401

        checks["gmsh"] = True
        log("  Gmsh: OK")
    except ImportError as e:
        log(f"  FATAL: Gmsh not available: {e}")
        sys.exit(1)

    try:
        from mpi4py import MPI  # noqa: F401

        checks["mpi4py"] = True
        log("  MPI: OK")
    except ImportError as e:
        log(f"  FATAL: mpi4py not available: {e}")
        sys.exit(1)

    try:
        from milestone2 import phase2_light_3d as _p2  # noqa: F401
        from milestone2 import phase3_electrochemistry_3d as _p3  # noqa: F401
        from milestone2 import phase1_fluid_3d as _p1  # noqa: F401
        from milestone2 import phase4_species_3d as _p4  # noqa: F401
        from milestone2 import phase5_heat_3d as _p5  # noqa: F401
        from milestone2 import phase6_coupled_3d as _p6  # noqa: F401
        from milestone2 import phase7_parametric_3d as _p7  # noqa: F401
        from milestone2 import phase8_validation_3d as _p8  # noqa: F401
        from milestone2 import mesh_3d as _m  # noqa: F401

        checks["all_modules"] = True
        log("  All M2 modules: OK")
    except ImportError as e:
        log(f"  FATAL: Module import failed: {e}")
        sys.exit(1)

    log("  Pre-flight: ALL PASS")
    return checks


# =============================================================================
# STEP 1: Analytical consistency check (fast, <10s)
# =============================================================================
def step1_analytical_consistency():
    """Run Phase 8 analytical consistency check."""
    log("=" * 70)
    log("STEP 1: Analytical Operating-Point Consistency (Phase 8)")
    log("=" * 70)

    from milestone2.phase8_validation_3d import run_analytical_consistency_check

    t0 = time.time()
    result = run_analytical_consistency_check(verbose=True)
    dt = time.time() - t0

    checks = result["checks"]
    all_pass = all(checks.values())

    log(f"  Time: {dt:.1f}s")
    log(f"  Result: {'ALL PASS' if all_pass else 'SOME FAILURES'}")

    return {
        "step": "analytical_consistency",
        "time_s": dt,
        "all_pass": all_pass,
        "checks": checks,
        "STH": result["STH_pct"],
        "J_op": result["J_op"],
        "charge_imbalance": result["charge_imbalance"],
    }


# =============================================================================
# STEP 2: Parametric voltage sweep (analytical, ~30s)
# =============================================================================
def step2_voltage_sweep():
    """Run Phase 7 voltage sweep (0D analytical, no FEM)."""
    log("=" * 70)
    log("STEP 2: Voltage Sweep (Phase 7, analytical)")
    log("=" * 70)

    from milestone2.phase7_parametric_3d import voltage_sweep, irradiance_sweep

    t0 = time.time()
    v_results = voltage_sweep(verbose=True)
    dt_v = time.time() - t0
    log(f"  Voltage sweep time: {dt_v:.1f}s")

    t0 = time.time()
    i_results = irradiance_sweep(verbose=True)
    dt_i = time.time() - t0
    log(f"  Irradiance sweep time: {dt_i:.1f}s")

    max_sth = float(np.max(v_results["STH"]))
    optimal_V = float(v_results["voltages"][np.argmax(v_results["STH"])])

    log(f"  Peak STH from voltage sweep: {max_sth:.4f}% at V={optimal_V:.2f}V")
    log(f"  All STH <= 100: {'PASS' if max_sth <= 100 else 'FAIL'}")

    return {
        "step": "voltage_sweep",
        "time_v_s": dt_v,
        "time_i_s": dt_i,
        "max_sth_pct": max_sth,
        "optimal_V": optimal_V,
        "sth_leq_100": max_sth <= 100,
        "n_voltage_points": len(v_results["voltages"]),
        "n_irradiance_points": len(i_results["suns"]),
    }


# =============================================================================
# STEP 3: Genuine GCI Mesh Convergence (3 mesh levels, ~2-4 hours)
# =============================================================================
def step3_mesh_convergence():
    """
    Run the FULL coupled pipeline at 3 mesh levels for genuine GCI.

    This is what C1/C2 audit findings demanded — actual mesh-dependent
    FEM quantities (velocity, temperature, species) at different resolutions.

    Mesh levels (MUMPS-verified):
      - Coarse:  lc_factor=3.0  (~7k elements)
      - Medium:  lc_factor=2.0  (~18k elements)
      - Fine:    lc_factor=1.2  (~72k elements)

    Metrics for GCI: u_max, delta_T, max species concentration
    """
    log("=" * 70)
    log("STEP 3: Genuine GCI Mesh Convergence Study (3 levels)")
    log("=" * 70)

    from milestone2.phase6_coupled_3d import run_coupled_3d

    def compute_gci(f_coarse: float, f_medium: float, f_fine: float, r: float = 2.0) -> dict:
        F_s = 1.25
        eps_21 = f_medium - f_fine
        eps_32 = f_coarse - f_medium
        if abs(eps_21) < 1e-30 or abs(eps_32) < 1e-30:
            return {"p": float("nan"), "f_exact": f_fine, "GCI_fine": 0.0, "GCI_coarse": 0.0, "eps_21": eps_21, "eps_32": eps_32}
        ratio = eps_32 / eps_21
        p = abs(np.log(abs(ratio))) / np.log(r) if ratio <= 0 and abs(eps_21) > 1e-30 else (np.log(ratio) / np.log(r) if ratio > 0 else 0.0)
        f_exact = f_fine + eps_21 / (r**p - 1) if abs(r**p - 1) > 1e-30 else f_fine
        GCI_fine = F_s * abs(eps_21) / max(abs(r**p - 1), 1e-30)
        GCI_coarse = F_s * abs(eps_32) / max(abs(r**p - 1), 1e-30)
        return {"p": p, "f_exact": f_exact, "GCI_fine": GCI_fine, "GCI_coarse": GCI_coarse, "eps_21": eps_21, "eps_32": eps_32}

    # Solver cascade: MUMPS (coarse/medium) → GMRES+hypre (fine, 122k elements)
    mesh_levels = [
        {"name": "coarse", "lc_factor": 3.0},
        {"name": "medium", "lc_factor": 2.0},
        {"name": "fine", "lc_factor": 1.0},
    ]

    level_results = []

    for i, level in enumerate(mesh_levels):
        log(
            f"\n  --- Mesh level {i+1}/3: {level['name']} (lc_factor={level['lc_factor']}) ---"
        )
        t0 = time.time()

        try:
            r = run_coupled_3d(
                lc_factor=level["lc_factor"], V_applied=1.8, verbose=True
            )
            dt = time.time() - t0

            metrics = {
                "name": level["name"],
                "lc_factor": level["lc_factor"],
                "elements": r["elements"],
                "nodes": r["nodes"],
                "time_s": dt,
                "u_max_error_pct": r["flow"]["u_max_error"],
                "delta_T_mK": r["heat"]["delta_T"] * 1e3,
                "STH_pct": r["echem"]["STH"],
                "eta_F_pct": r["echem"]["eta_F"] * 100,
                "all_positive": r["species"]["all_positive"],
                "solver_method": r["flow"]["solver_method"],
            }

            log(
                f"  {level['name']}: {metrics['elements']:,} elements, "
                f"u_err={metrics['u_max_error_pct']:.2f}%, "
                f"dT={metrics['delta_T_mK']:.4f} mK, "
                f"time={dt:.0f}s"
            )

            level_results.append(metrics)

        except Exception as e:
            log(f"  ERROR at {level['name']}: {e}")
            traceback.print_exc()
            level_results.append(
                {
                    "name": level["name"],
                    "lc_factor": level["lc_factor"],
                    "error": str(e),
                }
            )

    # Compute GCI if all 3 levels succeeded
    gci_results = {}
    if len(level_results) == 3 and all("error" not in lr for lr in level_results):
        log("\n  --- Computing GCI ---")

        for metric_name in ["u_max_error_pct", "delta_T_mK"]:
            f_coarse = level_results[0][metric_name]
            f_medium = level_results[1][metric_name]
            f_fine = level_results[2][metric_name]

            gci = compute_gci(f_coarse, f_medium, f_fine, r=2.0)
            gci_results[metric_name] = gci

            log(f"  GCI for {metric_name}:")
            log(f"    coarse={f_coarse:.6f}, medium={f_medium:.6f}, fine={f_fine:.6f}")
            log(f"    p={gci['p']:.2f}, GCI_fine={gci['GCI_fine']:.4e}")
    else:
        log("  WARNING: Not all mesh levels completed — GCI not computed.")

    return {
        "step": "mesh_convergence",
        "levels": level_results,
        "gci": gci_results,
    }


# =============================================================================
# STEP 4: Fine-mesh coupled at optimal voltage (if time allows)
# =============================================================================
def step4_fine_mesh_optimal():
    """Run fine-mesh coupled at the optimal voltage from sweep."""
    log("=" * 70)
    log("STEP 4: Fine-Mesh Coupled at Optimal Voltage")
    log("=" * 70)

    from milestone2.phase6_coupled_3d import run_coupled_3d, plot_results
    from milestone2.utils_3d import save_data

    # Use 1.8V (standard) — could swap for optimal from step 2
    t0 = time.time()
    r = run_coupled_3d(lc_factor=1.0, V_applied=1.8, verbose=True)
    dt = time.time() - t0

    # Save plots
    try:
        plot_results(r, verbose=True)
        log("  Plots saved.")
    except Exception as e:
        log(f"  Plot generation failed: {e}")

    # Save data
    try:
        save_data(
            "phase6_coupled_3d_fine",
            u_max_error=np.array([r["flow"]["u_max_error"]]),
            J_ph=np.array([r["light"]["J_ph"]]),
            eta_F=np.array([r["echem"]["eta_F"]]),
            STH=np.array([r["echem"]["STH"]]),
            delta_T=np.array([r["heat"]["delta_T"]]),
            all_positive=np.array([r["species"]["all_positive"]]),
            total_time=np.array([r["timings"]["total"]]),
        )
        log("  Data saved.")
    except Exception as e:
        log(f"  Data save failed: {e}")

    log(f"  Fine mesh at V=1.8V completed in {dt:.0f}s")
    log(f"  Elements: {r['elements']:,}")
    log(f"  u_max error: {r['flow']['u_max_error']:.2f}%")
    log(f"  delta_T: {r['heat']['delta_T']*1e3:.4f} mK")
    log(f"  STH: {r['echem']['STH']:.4f}%")

    return {
        "step": "fine_mesh_optimal",
        "time_s": dt,
        "elements": r["elements"],
        "nodes": r["nodes"],
        "u_max_error_pct": r["flow"]["u_max_error"],
        "delta_T_mK": r["heat"]["delta_T"] * 1e3,
        "STH_pct": r["echem"]["STH"],
        "eta_F_pct": r["echem"]["eta_F"] * 100,
        "solver_method": r["flow"]["solver_method"],
        "all_positive": r["species"]["all_positive"],
    }


# =============================================================================
# MAIN: Run everything
# =============================================================================
def run_external_script(script_path: str):
    import subprocess
    log(f"Running script: {script_path}")
    t0 = time.time()
    try:
        result = subprocess.run([sys.executable, script_path], check=True, text=True, capture_output=True)
        dt = time.time() - t0
        log(f"  {script_path} completed in {dt:.1f}s")
        return {"status": "success", "time_s": dt}
    except subprocess.CalledProcessError as e:
        log(f"  ERROR in {script_path}:\n{e.stderr[-1000:]}")
        return {"status": "error", "error": str(e)}

def main(full_viz=False, export=False):
    log("╔" + "═" * 68 + "╗")
    log("║  COMPREHENSIVE PEC REACTOR SIMULATION — FULL PIPELINE            ║")
    log("║  Started: " + timestamp() + "                                      ║")
    log("╚" + "═" * 68 + "╝")

    # Archive previous results before overwriting
    log("\n--- Archiving previous results ---")
    archive_path = archive_existing_results()

    all_results = {
        "started": timestamp(),
        "archive": str(archive_path) if archive_path else None,
        "steps": {},
    }

    # ---- MILESTONE 1 ----
    log("\n--- MILESTONE 1 (1D + 2D) ---")
    m1_scripts = [
        "milestone1/step1_light_absorption.py",
        "milestone1/step2_charge_transport.py",
        "milestone1/step3_electrochemistry.py",
        "milestone1/step4_coupled_1d.py",
        "milestone1/step5_fluid_flow_2d.py",
        "milestone1/step6_heat_transfer_2d.py",
        "milestone1/step7_coupled_2d.py",
        "milestone1/step8_parametric_studies.py"
    ]
    for script in m1_scripts:
        all_results["steps"][script] = run_external_script(script)

    # ---- MILESTONE 2: Pre-flight ----
    log("\n--- MILESTONE 2 (3D Code) ---")
    checks = step0_preflight()
    all_results["preflight"] = checks

    # ---- Step 1: Analytical consistency (fast) ----
    try:
        r1 = step1_analytical_consistency()
        all_results["steps"]["step1_consistency"] = r1
        if not r1["all_pass"]:
            log("CRITICAL: Analytical consistency failed. Aborting.")
            save_results(all_results)
            sys.exit(1)
    except Exception as e:
        log(f"CRITICAL: Step 1 failed: {e}")
        traceback.print_exc()
        all_results["steps"]["step1_consistency"] = {"error": str(e)}
        save_results(all_results)
        sys.exit(1)

    # ---- Step 2: Voltage sweep (fast) ----
    try:
        r2 = step2_voltage_sweep()
        all_results["steps"]["step2_sweep"] = r2
    except Exception as e:
        log(f"WARNING: Step 2 failed: {e}")
        traceback.print_exc()
        all_results["steps"]["step2_sweep"] = {"error": str(e)}

    # ---- Step 3: Genuine GCI mesh convergence (LONG) ----
    try:
        r3 = step3_mesh_convergence()
        all_results["steps"]["step3_gci"] = r3
    except Exception as e:
        log(f"WARNING: Step 3 failed: {e}")
        traceback.print_exc()
        all_results["steps"]["step3_gci"] = {"error": str(e)}

    # ---- Step 4: Fine-mesh at optimal V (LONG) ----
    try:
        r4 = step4_fine_mesh_optimal()
        all_results["steps"]["step4_fine"] = r4
    except Exception as e:
        log(f"WARNING: Step 4 failed: {e}")
        traceback.print_exc()
        all_results["steps"]["step4_fine"] = {"error": str(e)}

    # ---- MILESTONE 4: Tier 1 Visualizations ----
    log("\n--- MILESTONE 4 (Tier 1 Visualizations) ---")
    try:
        from milestone2.visualize_3d import run_tier1_visualizations
        # Reuse Step 4 coupled results if available (avoid re-running simulation)
        coupled_data = None
        if "step4_fine" in all_results["steps"] and "error" not in all_results["steps"].get("step4_fine", {}):
            # Step 4 ran successfully — but we need actual Python objects, not JSON.
            # Run a coarse solve specifically for visualization (faster than fine).
            pass
        t0 = time.time()
        r_viz = run_tier1_visualizations(coupled_results=coupled_data, verbose=True)
        dt_viz = time.time() - t0
        all_results["steps"]["m4_tier1_viz"] = {
            "time_s": dt_viz,
            "n_files": r_viz["n_files"],
            "files": r_viz["files"],
            "errors": [{"name": e[0], "msg": e[1]} for e in r_viz["errors"]],
        }
        log(f"  M4 Tier 1: {r_viz['n_files']} files in {dt_viz:.1f}s")
    except Exception as e:
        log(f"WARNING: M4 visualization failed: {e}")
        traceback.print_exc()
        all_results["steps"]["m4_tier1_viz"] = {"error": str(e)}

    # ---- MILESTONE 4: Tier 2 Visualizations (--full-viz only) ----
    if full_viz:
        log("\n--- MILESTONE 4 (Tier 2 Animations & Composites) ---")
        try:
            from milestone2.visualize_3d import run_tier2_visualizations
            t0 = time.time()
            r_viz2 = run_tier2_visualizations(coupled_results=None, verbose=True)
            dt_viz2 = time.time() - t0
            all_results["steps"]["m4_tier2_viz"] = {
                "time_s": dt_viz2,
                "n_files": r_viz2["n_files"],
                "files": r_viz2["files"],
                "errors": [{"name": e[0], "msg": e[1]} for e in r_viz2["errors"]],
            }
            log(f"  M4 Tier 2: {r_viz2['n_files']} files in {dt_viz2:.1f}s")
        except Exception as e:
            log(f"WARNING: M4 Tier 2 visualization failed: {e}")
            traceback.print_exc()
            all_results["steps"]["m4_tier2_viz"] = {"error": str(e)}
    else:
        log("\n--- MILESTONE 4 (Tier 2 skipped — use --full-viz to enable) ---")

    # ---- MILESTONE 4: Tier 3 Exports (--export only) ----
    if export:
        log("\n--- MILESTONE 4 (Tier 3 XDMF/VTK/HTML Exports) ---")
        try:
            from milestone2.export_3d import run_tier3_exports
            t0 = time.time()
            r_exp = run_tier3_exports(coupled_results=None, verbose=True)
            dt_exp = time.time() - t0
            all_results["steps"]["m4_tier3_export"] = {
                "time_s": dt_exp,
                "n_files": r_exp["n_files"],
                "files": r_exp["files"],
                "errors": [{"name": e[0], "msg": e[1]} for e in r_exp["errors"]],
            }
            log(f"  M4 Tier 3: {r_exp['n_files']} files in {dt_exp:.1f}s")
        except Exception as e:
            log(f"WARNING: M4 Tier 3 export failed: {e}")
            traceback.print_exc()
            all_results["steps"]["m4_tier3_export"] = {"error": str(e)}
    else:
        log("\n--- MILESTONE 4 (Tier 3 skipped — use --export to enable) ---")

    # ---- MILESTONE 3: Scale-up ----
    log("\n--- MILESTONE 3 (Scale-up Projections) ---")
    m3_scripts = [
        "scaleup/unit_cell_performance.py",
        "scaleup/module_scaling.py",
        "scaleup/kenya_projection.py",
        "scaleup/aspen_export.py"
    ]
    for script in m3_scripts:
        all_results["steps"][script] = run_external_script(script)

    # ---- Final summary ----
    all_results["completed"] = timestamp()
    save_results(all_results)

    log("\n" + "╔" + "═" * 68 + "╗")
    log("║  FULL PIPELINE COMPLETE                                          ║")
    log("║  Completed: " + timestamp() + "                                    ║")
    log("╚" + "═" * 68 + "╝")

    log(f"\n  Full results: {LOG_FILE}")
    log(f"  Plots: {PROJECT_ROOT / 'results' / 'plots'}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Comprehensive PEC Reactor Simulation — Full Pipeline"
    )
    parser.add_argument(
        "--full-viz", action="store_true",
        help="Enable Tier 2 visualizations (animations + composite figures)"
    )
    parser.add_argument(
        "--export", action="store_true",
        help="Enable Tier 3 exports (XDMF, VTK, HTML for ParaView/browser)"
    )
    cli_args = parser.parse_args()
    main(full_viz=cli_args.full_viz, export=cli_args.export)
