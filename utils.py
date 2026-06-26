"""
PEC Simulation — Shared Utilities
==================================
Plotting configuration, file I/O, and physics helper functions.
Shared by milestone1/ and milestone2/ modules.
"""

import numpy as np
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
DATA_DIR = RESULTS_DIR / "data"

# Ensure output directories exist
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


def ensure_dirs():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def check_conservation(name, expected, actual, tolerance=0.01):
    error = abs(expected - actual) / max(abs(expected), 1e-10)
    status = "PASS" if error <= tolerance else "FAIL"
    print(f"  Conservation [{name}]: {status} (Error = {error*100:.2f}%)")


# =============================================================================
# Matplotlib Configuration
# =============================================================================
def setup_plotting():
    """Configure matplotlib for publication-quality figures."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    plt.style.use("default")
    mpl.rcParams.update(
        {
            "figure.figsize": (8, 6),
            "figure.dpi": 150,
            "font.size": 12,
            "font.family": "serif",
            "axes.labelsize": 14,
            "axes.titlesize": 16,
            "legend.fontsize": 11,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )
    return plt


def save_figure(fig, name, formats=("png", "pdf")):
    """Save figure in multiple formats to results/plots/."""
    for fmt in formats:
        filepath = PLOTS_DIR / f"{name}.{fmt}"
        fig.savefig(filepath, format=fmt, bbox_inches="tight")
    print(f"  Saved: {name} ({', '.join(formats)})")


# =============================================================================
# Data I/O
# =============================================================================
def save_data(name, **arrays):
    """Save numpy arrays to results/data/."""
    filepath = DATA_DIR / f"{name}.npz"
    np.savez(filepath, **arrays)
    print(f"  Saved data: {filepath.name}")


def load_data(name):
    """Load numpy arrays from results/data/."""
    filepath = DATA_DIR / f"{name}.npz"
    return np.load(filepath)


# =============================================================================
# Physics Helpers
# =============================================================================
def thermal_voltage(T=298.15):
    """Thermal voltage V_T = k_B * T / q [V]."""
    from config import CONST

    return CONST.k_B * T / CONST.q


def faradaic_efficiency(j_OER, j_CER):
    """
    Calculate Faradaic efficiency for oxygen evolution (H₂ production).
    η_F = j_OER / (j_OER + j_CER)

    In seawater, CER competes with OER. Higher η_F means more
    current goes to useful H₂ production rather than Cl₂.
    """
    j_total = np.abs(j_OER) + np.abs(j_CER)
    return np.where(j_total > 0, np.abs(j_OER) / j_total, 0.0)


def sth_efficiency(j_op, V_th=1.23, irradiance=1000.0, eta_F=1.0):
    """
    Solar-to-Hydrogen efficiency.
    STH = (j_op * V_th * η_F) / P_solar
    """
    return (np.abs(j_op) * V_th * eta_F) / irradiance * 100  # percent
