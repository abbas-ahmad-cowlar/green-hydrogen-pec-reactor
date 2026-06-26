#!/usr/bin/env python3
"""
Kenya Site Projection (M3-Step 3)
==================================
Project annual H₂ production for a coastal Kenya installation.

Site conditions:
    - Location: Mombasa coast (Kenya)
    - Average irradiance: 850 W/m² (horizontal)
    - Peak sun hours: ~6 hr/day
    - Temperature range: 25-35°C (tropical)
    - Seawater: pH 8.1, 0.546M Cl⁻, σ = 5 S/m

References:
    - IRENA Green Hydrogen Cost 2030 target: $1-2/kg
    - Karthikeyan et al. (2025): 1000 kg/day benchmark
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def kenya_projection(
    H2_kg_day_per_cell_peak: float,
    A_cell: float,
    target_kg_day: float = 5000.0,
    verbose: bool = True,
) -> dict:
    """
    Project annual H₂ production for Kenya coast site.

    Args:
        H2_kg_day_per_cell_peak: H₂ per cell at 1000 W/m² [kg/day]
        A_cell: electrode area per cell [m²]
        target_kg_day: target capacity [kg/day]
        verbose: print results

    Returns:
        dict with Kenya-specific projections
    """
    # ---- Kenya site parameters ----
    avg_irradiance = 850  # W/m² annual average during daylight
    peak_sun_hours = 6.0  # equivalent peak sun hours per day
    T_ambient_range = (25.0, 35.0)  # °C
    T_avg = 30.0  # °C average

    # Seasonal variation (Mombasa: 2 rainy seasons, ~Jan-Feb and Jun-Sep lower)
    # Monthly capacity factors (fraction of peak irradiance)
    monthly_cf = np.array(
        [
            0.95,  # Jan (hot, dry)
            0.90,  # Feb (short rains end)
            0.85,  # Mar (long rains start)
            0.75,  # Apr (long rains peak)
            0.70,  # May (long rains)
            0.65,  # Jun (cool, cloudy)
            0.60,  # Jul (cool, cloudy)
            0.65,  # Aug (cool, end)
            0.80,  # Sep (warming)
            0.85,  # Oct (short rains start)
            0.80,  # Nov (short rains)
            0.90,  # Dec (hot)
        ]
    )
    annual_cf = np.mean(monthly_cf)  # ~0.78

    # Diurnal cycle: no H₂ at night
    diurnal_fraction = peak_sun_hours / 24.0  # ~0.25

    # Temperature derating: higher T → faster kinetics but more recombination
    # Net effect: ~±5% in 25-35°C range (small for PEC)
    T_derating = 0.98  # slight penalty for avg 30°C vs 25°C

    # ---- Effective capacity factor ----
    effective_cf = diurnal_fraction * annual_cf * T_derating
    # ~0.25 × 0.78 × 0.98 ≈ 0.191

    # Scale from peak to Kenya conditions
    # Cell production at Kenya irradiance (linear with irradiance for photo-limited)
    irradiance_factor = avg_irradiance / 1000.0  # 0.85
    effective_per_cell = H2_kg_day_per_cell_peak * irradiance_factor * effective_cf

    # BOS and interconnection
    BOS = 0.87
    interconnection = 0.95  # 5% loss
    plant_per_cell = effective_per_cell * BOS * interconnection

    # Number of cells for target
    N_cells = int(np.ceil(target_kg_day / plant_per_cell))

    # ---- Annual production ----
    # Monthly production [kg]
    monthly_H2_kg = []
    days_per_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    for i in range(12):
        month_cf = monthly_cf[i] * diurnal_fraction * T_derating * irradiance_factor
        daily = N_cells * H2_kg_day_per_cell_peak * month_cf * BOS * interconnection
        monthly_H2_kg.append(daily * days_per_month[i])

    annual_H2_kg = sum(monthly_H2_kg)
    annual_H2_tonnes = annual_H2_kg / 1000.0

    # ---- Seawater requirements ----
    # 9 L water per kg H₂ (theoretical minimum ~8.9, practical ~15-20 with losses)
    practical_water_factor = 18.0  # L seawater per kg H₂ (includes desalination reject)
    daily_seawater_L = target_kg_day * practical_water_factor
    daily_seawater_m3 = daily_seawater_L / 1000.0

    # Brine discharge: ~60% of intake (after RO pre-treatment for electrolyte purity)
    brine_m3_day = daily_seawater_m3 * 0.6

    # ---- LCOH estimate ----
    # PEC LCOH ranges from IRENA/literature:
    # Current (2024): $5-15/kg (lab scale)
    # Near-term (2030): $2-6/kg (with scale-up)
    # Optimistic (2035+): $1-3/kg
    #
    # Components at scale (per Pinaud et al., 2013):
    capex_per_m2 = 200.0  # $/m² photoelectrode (optimistic, target)
    total_electrode_m2 = N_cells * A_cell
    total_capex = total_electrode_m2 * capex_per_m2

    plant_lifetime_years = 20
    opex_fraction = 0.03  # 3% of CAPEX per year
    total_opex = total_capex * opex_fraction * plant_lifetime_years
    total_H2_kg_lifetime = annual_H2_kg * plant_lifetime_years

    LCOH = (total_capex + total_opex) / total_H2_kg_lifetime

    results = {
        # Site
        "location": "Mombasa coast, Kenya",
        "avg_irradiance_W_m2": avg_irradiance,
        "peak_sun_hours": peak_sun_hours,
        "T_avg_C": T_avg,
        "annual_capacity_factor": annual_cf,
        "effective_capacity_factor": effective_cf,
        # Production
        "N_cells": N_cells,
        "target_kg_day": target_kg_day,
        "annual_H2_tonnes": annual_H2_tonnes,
        "monthly_H2_kg": monthly_H2_kg,
        "monthly_capacity_factors": monthly_cf.tolist(),
        # Water
        "seawater_intake_m3_day": daily_seawater_m3,
        "brine_discharge_m3_day": brine_m3_day,
        # Economics
        "LCOH_usd_per_kg": LCOH,
        "total_capex_usd": total_capex,
        "total_electrode_area_m2": total_electrode_m2,
        "plant_lifetime_years": plant_lifetime_years,
    }

    if verbose:
        print("=" * 60)
        print(f"Kenya Site Projection — {target_kg_day:.0f} kg H₂/day")
        print("=" * 60)
        print("  Location:           Mombasa coast, Kenya")
        print(f"  Avg irradiance:     {avg_irradiance} W/m²")
        print(f"  Peak sun hours:     {peak_sun_hours} hr/day")
        print(
            f"  Temperature:        {T_avg}°C (range: {T_ambient_range[0]}-{T_ambient_range[1]}°C)"
        )
        print(f"  Annual CF:          {annual_cf:.2f}")
        print(f"  Effective CF:       {effective_cf:.3f} (diurnal × seasonal × temp)")
        print()
        print(f"  Cells required:     {N_cells:,}")
        print(f"  Electrode area:     {total_electrode_m2:,.0f} m²")
        print()
        print(f"  Annual H₂:          {annual_H2_tonnes:,.1f} tonnes/year")
        print(f"  Daily target:       {target_kg_day:,.0f} kg/day")
        print()
        print(f"  Seawater intake:    {daily_seawater_m3:,.1f} m³/day")
        print(f"  Brine discharge:    {brine_m3_day:,.1f} m³/day")
        print()
        print(f"  LCOH estimate:      ${LCOH:.2f}/kg H₂")
        print(f"  Total CAPEX:        ${total_capex:,.0f}")
        print("  IRENA 2030 target:  $1-2/kg")

        print("\n  Monthly Production Profile:")
        months = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        for m, kg, cf in zip(months, monthly_H2_kg, monthly_cf):
            bar = "█" * int(cf * 20)
            print(f"    {m}: {kg/1000:6.1f} t  CF={cf:.2f} {bar}")

    return results


def run_kenya_projection(verbose: bool = True) -> dict:
    """Run full Kenya site projection."""
    from scaleup.unit_cell_performance import run_unit_cell_extraction
    from milestone2.config_3d import GEOM

    uc = run_unit_cell_extraction(verbose=verbose)
    A_cell = GEOM.length * GEOM.width

    if verbose:
        print()

    # 1,000 kg/day
    r1k = kenya_projection(
        uc["H2_kg_day"], A_cell, target_kg_day=1000.0, verbose=verbose
    )

    if verbose:
        print()

    # 5,000 kg/day (stretch target)
    r5k = kenya_projection(
        uc["H2_kg_day"], A_cell, target_kg_day=5000.0, verbose=verbose
    )

    return {"unit_cell": uc, "kenya_1000": r1k, "kenya_5000": r5k}


if __name__ == "__main__":
    run_kenya_projection()
