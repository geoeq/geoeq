r"""
California Bearing Ratio (CBR) test processing for GeoEq.

Functions
---------
cbr_test
    Process CBR test data → CBR value (ASTM D1883).
cbr_plot
    Plot load–penetration curve with standard crushed-rock overlay.

References
----------
Das, B. M. (2021). *Principles of Geotechnical Engineering*, 10th ed., Ch. 5.
ASTM D1883 (2016). Standard Test Method for California Bearing Ratio.
"""

from typing import Dict, List, Optional, Union
import numpy as np
from geoeq.core.validation import check_positive, check_non_negative


# Standard stress of crushed rock at 2.54 and 5.08 mm penetration (kPa)
_STANDARD_STRESS_2_54 = 6894.8   # 1000 psi
_STANDARD_STRESS_5_08 = 10342.1  # 1500 psi


def _cbr_values(penetration, load, area_mm2: float) -> Dict[str, float]:
    """CBR from a load (kN) - penetration (mm) curve, for lab and field."""
    p = np.asarray(penetration, dtype=float)
    f = np.asarray(load, dtype=float)
    if len(p) != len(f):
        raise ValueError("penetration and load must have the same length.")
    if len(p) < 3:
        raise ValueError("Need at least 3 data points.")
    if np.any(np.diff(p) <= 0):
        raise ValueError("penetration must increase from reading to reading.")
    check_positive(area_mm2, "area")

    # Zero correction: a curve that starts concave upward is moved so that
    # its steepest part, extended down, passes through the origin.
    slope = np.diff(f) / np.diff(p)
    slope = np.where(p[:-1] < 5.08, slope, -np.inf)
    i = int(np.argmax(slope))
    offset = 0.0
    if i > 0 and slope[i] > 0:
        offset = max(0.0, float(p[i] - f[i] / slope[i]))

    if p[-1] < 2.54 + offset - 1e-9:
        raise ValueError(
            f"The readings end at {p[-1]:g} mm; 2.54 mm with the zero "
            f"correction is at {2.54 + offset:.2f} mm.")
    out = {}
    for name, depth, stress in (
            ("2_54", 2.54, _STANDARD_STRESS_2_54),
            ("5_08", 5.08, _STANDARD_STRESS_5_08)):
        reached = p[-1] >= depth + offset - 1e-9
        F = float(np.interp(depth + offset, p, f)) if reached else np.nan
        out["load_" + name] = F
        out["CBR_" + name] = F / (stress * area_mm2 * 1e-6) * 100.0
    out["CBR"] = float(np.nanmax([out["CBR_2_54"], out["CBR_5_08"]]))
    out["zero_offset"] = offset
    return out


def cbr_test(
    penetration: Union[List[float], np.ndarray],
    load: Union[List[float], np.ndarray],
    area: float = 19.35,
) -> Dict[str, float]:
    r"""
    Process CBR test data — compute the California Bearing Ratio.

    .. math::

        CBR\,(\%) = \frac{P_{\text{test}}}{P_{\text{standard}}} \times 100

    where :math:`P_{\text{test}}` is the load at 2.54 mm or 5.08 mm
    penetration and :math:`P_{\text{standard}}` is the standard load
    for crushed rock at the same penetration.

    The standard loads are 1000 and 1500 psi (6.9 and 10.3 MPa) times the
    piston area: 13.34 and 20.01 kN for the standard piston.

    A curve that starts concave upward is first corrected for the zero
    point: its steepest part is extended down to the penetration axis, and
    2.54 and 5.08 mm are measured from there (ASTM D1883).

    The CBR is reported as the **larger** of the values at 2.54 mm and
    5.08 mm penetration.

    Parameters
    ----------
    penetration : array_like
        Piston penetration values (mm), increasing.
    load : array_like
        Corresponding load values (kN).
    area : float, default 19.35
        Piston area (cm²). Standard CBR piston diameter = 49.63 mm.

    Returns
    -------
    dict
        ``'CBR'`` : float — California Bearing Ratio (%).
        ``'CBR_2_54'`` : float — CBR at 2.54 mm penetration (%).
        ``'CBR_5_08'`` : float — CBR at 5.08 mm penetration (%).
        ``'load_2_54'`` : float — test load at 2.54 mm (kN).
        ``'load_5_08'`` : float — test load at 5.08 mm (kN).
        ``'zero_offset'`` : float — zero correction (mm), 0 if none.

        The values at 5.08 mm are nan if the test stopped before.

    References
    ----------
    Das (2021), Section 5.9; ASTM D1883.

    Examples
    --------
    >>> from geoeq.lab.cbr import cbr_test
    >>> pen = [0, 0.64, 1.27, 2.54, 3.81, 5.08, 7.62, 10.16, 12.70]
    >>> load = [0, 0.8, 1.9, 4.2, 6.1, 7.8, 10.5, 12.1, 13.2]
    >>> res = cbr_test(pen, load)
    >>> round(res['CBR'], 1), round(res['zero_offset'], 2)
    (40.1, 0.22)
    """
    return _cbr_values(penetration, load, area * 100.0)


def cbr_plot(
    penetration: Union[List[float], np.ndarray],
    load: Union[List[float], np.ndarray],
    area: float = 19.35,
    ax=None,
    save_as: Optional[str] = None,
) -> Dict:
    r"""
    Plot CBR load–penetration curve with standard reference points.

    Parameters
    ----------
    penetration : array_like
        Penetration values (mm).
    load : array_like
        Load values (kN).
    area : float, default 19.35
        Piston area (cm²).
    ax : matplotlib.axes.Axes, optional
    save_as : str, optional

    Returns
    -------
    dict
        ``'CBR'``, ``'ax'``, etc.

    Examples
    --------
    >>> from geoeq.lab.cbr import cbr_plot
    >>> pen = [0, 0.64, 1.27, 2.54, 3.81, 5.08, 7.62, 10.16, 12.70]
    >>> load = [0, 0.8, 1.9, 4.2, 6.1, 7.8, 10.5, 12.1, 13.2]
    >>> res = cbr_plot(pen, load)
    """
    import matplotlib.pyplot as plt

    p = np.asarray(penetration, dtype=float)
    f = np.asarray(load, dtype=float)

    result = cbr_test(p, f, area)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.get_figure()

    idx = np.argsort(p)
    ax.plot(p[idx], f[idx], "bo-", markersize=6, linewidth=1.5, label="Test data")

    # Reference lines at 2.54 and 5.08 mm
    offset = result["zero_offset"]
    for pen_val, load_val, cbr_val in [
        (2.54 + offset, result["load_2_54"], result["CBR_2_54"]),
        (5.08 + offset, result["load_5_08"], result["CBR_5_08"]),
    ]:
        if np.isnan(load_val):
            continue
        ax.axvline(pen_val, color="red", linestyle="--", alpha=0.5)
        ax.plot(pen_val, load_val, "r*", markersize=12)
        ax.annotate(f"CBR={cbr_val:.1f}%",
                    xy=(pen_val, load_val),
                    xytext=(pen_val + 0.5, load_val + 0.5),
                    fontsize=9, color="red",
                    arrowprops=dict(arrowstyle="->", color="red", alpha=0.5))

    # Standard reference loads
    ax.plot(2.54, _STANDARD_STRESS_2_54 * area * 1e-4, "gs", markersize=8,
            label="Standard (2.54 mm)")
    ax.plot(5.08, _STANDARD_STRESS_5_08 * area * 1e-4, "g^", markersize=8,
            label="Standard (5.08 mm)")

    ax.set_xlabel("Penetration (mm)", fontweight="bold")
    ax.set_ylabel("Load (kN)", fontweight="bold")
    ax.set_title(f"CBR Test — CBR = {result['CBR']:.1f}%", fontweight="bold")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    if save_as:
        plt.savefig(save_as, bbox_inches="tight", dpi=300)

    result["ax"] = ax
    return result
