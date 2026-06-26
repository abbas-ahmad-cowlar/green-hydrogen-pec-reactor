#!/usr/bin/env python3
"""
Module Scaling to Industrial Production (M3-Step 2)
====================================================
Scale from unit cell simulation to industrial-scale H₂ plant.

Hierarchy:
    Unit cell (1 cm × 1 cm) → Module (N cells) → Plant (N modules)
    Target: 1,000 kg H₂/day (with 5,000 kg/day Kenya projection)
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def compute_module_scaling(
    H2_kg_day_per_cell: float,
    A_cell: float,
    target_H2_kg_day: float = 1000.0,
    BOS_efficiency: float = 0.87,
    interconnection_loss: float = 0.05,
    capacity_factor: float = 0.22,
    module_cells: int = 100,
    verbose: bool = True,
) -> dict:
    """
    Scale unit cell to industrial plant.

    Args:
        H2_kg_day_per_cell: H₂ production per unit cell [kg/day] at peak conditions
        A_cell: area of one unit cell electrode [m²]
        target_H2_kg_day: target H₂ production [kg/day]
        BOS_efficiency: balance of system efficiency (0-1)
        interconnection_loss: fraction lost in module interconnection
        capacity_factor: fraction of time at peak operation (solar)
        module_cells: number of unit cells per module
        verbose: print results

    Returns:
        dict with scaling results
    """
    # Effective production per cell accounting for losses
    effective_per_cell = (
        H2_kg_day_per_cell
        * BOS_efficiency
        * (1.0 - interconnection_loss)
        * capacity_factor
    )

    # Number of cells and modules needed
    N_cells_total = np.ceil(target_H2_kg_day / effective_per_cell).astype(int)
    N_modules = np.ceil(N_cells_total / module_cells).astype(int)

    # Total areas
    total_electrode_area_m2 = N_cells_total * A_cell
    # Solar collector ~2× electrode area (spacing, structural)
    total_collector_area_m2 = total_electrode_area_m2 * 2.0
    # Land footprint ~4× collector (access roads, spacing, utilities)
    land_footprint_m2 = total_collector_area_m2 * 4.0
    land_footprint_ha = land_footprint_m2 / 1e4

    # Actual production
    actual_H2_kg_day = N_cells_total * effective_per_cell

    results = {
        "target_H2_kg_day": target_H2_kg_day,
        "effective_per_cell_kg_day": effective_per_cell,
        "N_cells_total": int(N_cells_total),
        "N_modules": int(N_modules),
        "module_cells": module_cells,
        "total_electrode_area_m2": total_electrode_area_m2,
        "total_collector_area_m2": total_collector_area_m2,
        "land_footprint_m2": land_footprint_m2,
        "land_footprint_ha": land_footprint_ha,
        "actual_H2_kg_day": actual_H2_kg_day,
        "BOS_efficiency": BOS_efficiency,
        "interconnection_loss": interconnection_loss,
        "capacity_factor": capacity_factor,
    }

    if verbose:
        print("=" * 60)
        print(f"Module Scaling — {target_H2_kg_day:.0f} kg H₂/day Target")
        print("=" * 60)
        print(f"  Per-cell (peak):    {H2_kg_day_per_cell:.4e} kg/day")
        print(f"  Per-cell (effective): {effective_per_cell:.4e} kg/day")
        print(f"    BOS efficiency:   {BOS_efficiency*100:.0f}%")
        print(f"    Interconnection:  {interconnection_loss*100:.0f}% loss")
        print(f"    Capacity factor:  {capacity_factor*100:.0f}%")
        print()
        print(f"  Total cells:        {N_cells_total:,}")
        print(f"  Modules ({module_cells} cells/module): {N_modules:,}")
        print(f"  Electrode area:     {total_electrode_area_m2:,.0f} m²")
        print(f"  Collector area:     {total_collector_area_m2:,.0f} m²")
        print(f"  Land footprint:     {land_footprint_ha:,.1f} ha")
        print(f"  Actual production:  {actual_H2_kg_day:,.1f} kg H₂/day")

    return results


def sensitivity_analysis(
    H2_kg_day_per_cell: float,
    A_cell: float,
    verbose: bool = True,
) -> dict:
    """Run sensitivity on BOS, capacity factor, and target scale."""
    results = {}

    if verbose:
        print("\n" + "=" * 60)
        print("Sensitivity Analysis")
        print("=" * 60)

    # Capacity factor sensitivity
    cap_factors = [0.15, 0.20, 0.22, 0.25, 0.30]
    cap_results = []
    for cf in cap_factors:
        r = compute_module_scaling(
            H2_kg_day_per_cell,
            A_cell,
            target_H2_kg_day=1000.0,
            capacity_factor=cf,
            verbose=False,
        )
        cap_results.append(r)
    results["capacity_factor"] = {
        "values": cap_factors,
        "N_modules": [r["N_modules"] for r in cap_results],
        "land_ha": [r["land_footprint_ha"] for r in cap_results],
    }

    if verbose:
        print("\n  Capacity Factor Sensitivity (1000 kg/day target):")
        print(f"  {'CF':>6} | {'Modules':>10} | {'Cells':>12} | {'Land (ha)':>10}")
        print("  " + "-" * 50)
        for cf, r in zip(cap_factors, cap_results):
            print(
                f"  {cf*100:5.0f}% | {r['N_modules']:>10,} | "
                f"{r['N_cells_total']:>12,} | {r['land_footprint_ha']:>10,.1f}"
            )

    # BOS efficiency sensitivity
    bos_vals = [0.80, 0.85, 0.87, 0.90, 0.95]
    bos_results = []
    for bos in bos_vals:
        r = compute_module_scaling(
            H2_kg_day_per_cell,
            A_cell,
            target_H2_kg_day=1000.0,
            BOS_efficiency=bos,
            verbose=False,
        )
        bos_results.append(r)
    results["BOS"] = {
        "values": bos_vals,
        "N_modules": [r["N_modules"] for r in bos_results],
        "land_ha": [r["land_footprint_ha"] for r in bos_results],
    }

    if verbose:
        print("\n  BOS Efficiency Sensitivity (1000 kg/day target):")
        print(f"  {'BOS':>6} | {'Modules':>10} | {'Cells':>12} | {'Land (ha)':>10}")
        print("  " + "-" * 50)
        for bos, r in zip(bos_vals, bos_results):
            print(
                f"  {bos*100:5.0f}% | {r['N_modules']:>10,} | "
                f"{r['N_cells_total']:>12,} | {r['land_footprint_ha']:>10,.1f}"
            )

    return results


def run_module_scaling(verbose: bool = True) -> dict:
    """Run full module scaling analysis."""
    from scaleup.unit_cell_performance import run_unit_cell_extraction
    from milestone2.config_3d import GEOM

    # Get unit cell performance
    uc = run_unit_cell_extraction(verbose=verbose)

    A_cell = GEOM.length * GEOM.width  # m²

    if verbose:
        print()

    # Scale to 1,000 kg/day
    r1k = compute_module_scaling(
        uc["H2_kg_day"],
        A_cell,
        target_H2_kg_day=1000.0,
        verbose=verbose,
    )

    # Scale to 5,000 kg/day (Kenya stretch target)
    if verbose:
        print()
    r5k = compute_module_scaling(
        uc["H2_kg_day"],
        A_cell,
        target_H2_kg_day=5000.0,
        verbose=verbose,
    )

    # Sensitivity
    sens = sensitivity_analysis(uc["H2_kg_day"], A_cell, verbose=verbose)

    return {
        "unit_cell": uc,
        "scale_1000": r1k,
        "scale_5000": r5k,
        "sensitivity": sens,
    }


if __name__ == "__main__":
    run_module_scaling()
