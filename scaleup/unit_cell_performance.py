#!/usr/bin/env python3
"""
Unit Cell Performance Extraction (M3-Step 1)
=============================================
Extract per-cell H₂, O₂, Cl₂ production rates from simulation results.

References:
    - H₂ rate: |J_HER| × A_electrode × η_F / (2F)  [mol/s]
    - O₂ rate: J_OER × A_electrode / (4F)            [mol/s]
    - Cl₂ rate: J_CER × A_electrode / (2F)           [mol/s]
    - Energy efficiency: (H₂_rate × HHV_H₂) / (P_solar × A_collector)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---- Physical constants ----
# Faraday constant [C/mol] — from NIST CODATA 2018
F = 96485.33212
HHV_H2 = 285.83e3  # Higher heating value of H₂ [J/mol]
M_H2 = 2.016e-3  # Molar mass of H₂ [kg/mol]
M_O2 = 32.0e-3  # Molar mass of O₂ [kg/mol]
M_Cl2 = 70.9e-3  # Molar mass of Cl₂ [kg/mol]
M_H2O = 18.015e-3  # Molar mass of H₂O [kg/mol]


def extract_unit_cell_performance(
    J_op: float,
    eta_F: float,
    J_OER: float,
    J_CER: float,
    A_electrode: float,
    P_solar: float = 1000.0,
    V_applied: float = 1.8,
    verbose: bool = True,
) -> dict:
    """
    Extract production rates and efficiencies from a unit cell.

    Args:
        J_op: Operating current density [A/m²] (= |J_HER| at cathode)
        eta_F: Faradaic efficiency for H₂ (fraction, 0-1)
        J_OER: OER partial current density [A/m²]
        J_CER: CER partial current density [A/m²]
        A_electrode: Electrode area [m²]
        P_solar: Solar irradiance [W/m²]
        V_applied: Applied voltage [V]
        verbose: Print results

    Returns:
        dict with all production rates and efficiencies
    """
    # ---- Production rates [mol/s] ----
    # H₂: 2H⁺ + 2e⁻ → H₂ (n=2 electrons per molecule)
    H2_mol_s = J_op * A_electrode * eta_F / (2 * F)

    # O₂: 2H₂O → O₂ + 4H⁺ + 4e⁻ (n=4)
    O2_mol_s = J_OER * A_electrode / (4 * F)

    # Cl₂: 2Cl⁻ → Cl₂ + 2e⁻ (n=2)
    Cl2_mol_s = J_CER * A_electrode / (2 * F)

    # ---- Convert to practical units ----
    H2_g_hr = H2_mol_s * M_H2 * 1e3 * 3600  # g/hr
    H2_kg_day = H2_mol_s * M_H2 * 3600 * 24  # kg/day
    O2_g_hr = O2_mol_s * M_O2 * 1e3 * 3600
    Cl2_g_hr = Cl2_mol_s * M_Cl2 * 1e3 * 3600

    # ---- Water consumption ----
    # Electrolysis: H₂O → H₂ + ½O₂ (1 mol H₂O per mol H₂)
    H2O_mol_s = H2_mol_s / eta_F  # Total water consumed (including CER losses)
    H2O_L_day = H2O_mol_s * M_H2O * 1e3 * 86400  # L/day (ρ_water ≈ 1 kg/L)

    # ---- Energy efficiency ----
    P_input = P_solar * A_electrode  # Solar power on electrode [W]
    E_electricity = J_op * A_electrode * V_applied  # Electrical power [W]
    P_H2_chemical = H2_mol_s * HHV_H2  # Chemical energy in H₂ [W]

    # STH = chemical energy / solar energy
    STH_check = P_H2_chemical / P_input * 100 if P_input > 0 else 0

    # Electrical efficiency
    eta_electrical = P_H2_chemical / E_electricity * 100 if E_electricity > 0 else 0

    results = {
        # Production rates
        "H2_mol_s": H2_mol_s,
        "H2_g_hr": H2_g_hr,
        "H2_kg_day": H2_kg_day,
        "O2_mol_s": O2_mol_s,
        "O2_g_hr": O2_g_hr,
        "Cl2_mol_s": Cl2_mol_s,
        "Cl2_g_hr": Cl2_g_hr,
        # Water
        "H2O_mol_s": H2O_mol_s,
        "H2O_L_day": H2O_L_day,
        # Energy
        "P_solar_W": P_input,
        "P_electrical_W": E_electricity,
        "P_H2_chemical_W": P_H2_chemical,
        "STH_pct": STH_check,
        "eta_electrical_pct": eta_electrical,
        # Inputs
        "J_op_A_m2": J_op,
        "eta_F": eta_F,
        "A_electrode_m2": A_electrode,
    }

    if verbose:
        print("=" * 60)
        print("Unit Cell Performance Extraction (M3-Step 1)")
        print("=" * 60)
        print(f"  Electrode area:     {A_electrode*1e4:.2f} cm²")
        print(f"  Operating current:  {J_op:.2f} A/m² = {J_op/10:.2f} mA/cm²")
        print(f"  Faradaic efficiency: {eta_F*100:.2f}%")
        print()
        print("  Production Rates (per unit cell):")
        print(
            f"    H₂:  {H2_mol_s:.4e} mol/s = {H2_g_hr:.4e} g/hr = {H2_kg_day:.4e} kg/day"
        )
        print(f"    O₂:  {O2_mol_s:.4e} mol/s = {O2_g_hr:.4e} g/hr")
        print(f"    Cl₂: {Cl2_mol_s:.4e} mol/s = {Cl2_g_hr:.4e} g/hr")
        print()
        print(f"  Water consumption:  {H2O_L_day:.4e} L/day")
        print(f"  STH efficiency:     {STH_check:.4f}%")
        print(f"  Electrical eff.:    {eta_electrical:.2f}%")

    return results


def run_unit_cell_extraction(verbose: bool = True) -> dict:
    """
    Run unit cell extraction using simulation results from Phase 3.

    Uses the electrochemistry operating point at nominal conditions
    (V=1.8V, G₀=1000 W/m², seawater pH 8.1).
    """
    from milestone2.phase2_light_3d import compute_photocurrent_map
    from milestone2.phase3_electrochemistry_3d import compute_operating_point
    from milestone2.config_3d import GEOM

    # Compute operating point
    light = compute_photocurrent_map(verbose=False)
    op = compute_operating_point(light, V_applied=1.8, verbose=False)

    # Electrode area: channel length × width (both surfaces)
    A_electrode = GEOM.length * GEOM.width  # m²

    return extract_unit_cell_performance(
        J_op=op["J_op"],
        eta_F=op["eta_F"],
        J_OER=abs(op["j_OER"]),
        J_CER=abs(op["j_CER"]),
        A_electrode=A_electrode,
        P_solar=1000.0,
        V_applied=1.8,
        verbose=verbose,
    )


if __name__ == "__main__":
    run_unit_cell_extraction()
