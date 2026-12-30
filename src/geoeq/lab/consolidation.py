r"""
Consolidation (oedometer) test processing for GeoEq.

Functions
---------
oedometer
    Process one-dimensional consolidation data → e-log(p) curve, Cc, Cr.
preconsolidation
    Determine preconsolidation pressure by Casagrande's construction.
compression_index
    Empirical correlations for Cc (6 methods).
cv
    Coefficient of consolidation from log-time or root-time fitting.
oedometer_plot
    Publication-quality e-log(p) curve with pc extraction.

References
----------
Das, B. M. (2021). *Principles of Geotechnical Engineering*, 10th ed., Ch. 7.
ASTM D2435 (2011). Standard Test Method for 1-D Consolidation.
Casagrande, A. (1936). The determination of the preconsolidation load.
Terzaghi, K. et al. (1996). *Soil Mechanics in Engineering Practice*, 3rd ed.
"""

from typing import Dict, List, Optional, Union
import numpy as np
from geoeq.core.validation import check_positive, check_non_negative


def _virgin_loading(s: np.ndarray) -> np.ndarray:
    """Indices of the readings at a higher stress than any before them."""
    previous_max = np.concatenate(([0.0], np.maximum.accumulate(s)[:-1]))
    return np.flatnonzero(s > previous_max)


def _swelling_index(log_s: np.ndarray, e: np.ndarray) -> Optional[float]:
    """Slope of the longest unloading branch, or None without unloading."""
    best, slope, i = 0.0, None, 0
    while i < len(log_s) - 1:
        j = i
        while j < len(log_s) - 1 and log_s[j + 1] < log_s[j]:
            j += 1
        drop = log_s[i] - log_s[j]
        if drop > best:
            best, slope = drop, float((e[j] - e[i]) / drop)
        i = max(j, i + 1)
    return slope


def oedometer(
    stress: Union[List[float], np.ndarray],
    void_ratio: Union[List[float], np.ndarray],
) -> Dict:
    r"""
    Process oedometer (1-D consolidation) test data.

    Computes the compression index :math:`C_c`, recompression index
    :math:`C_r`, and identifies the virgin compression line (VCL).

    .. math::

        C_c = \frac{e_1 - e_2}{\log_{10}(\sigma'_2 / \sigma'_1)}
        \qquad \text{[Das Eq.\,7.9]}

    Parameters
    ----------
    stress : array_like
        Effective vertical stress for each load step (kPa), > 0, in the
        order of the test. Unloading and reloading steps may be included.
    void_ratio : array_like
        Void ratio at end of each load step.

    Returns
    -------
    dict
        ``'stress'`` : ndarray — stresses in test order (kPa).
        ``'void_ratio'`` : ndarray — corresponding void ratios.
        ``'Cc'`` : float — compression index: steepest slope between
        first-time loading steps on e–log p.
        ``'Cr'`` : float — recompression index: slope of the longest
        unloading branch or, without unloading, of the first two points.

    References
    ----------
    Das (2021), Ch. 7, Eq. 7.9.

    Examples
    --------
    >>> from geoeq.lab.consolidation import oedometer
    >>> stress = [25, 50, 100, 200, 400, 800]
    >>> e = [0.88, 0.86, 0.82, 0.74, 0.62, 0.48]
    >>> res = oedometer(stress, e)
    >>> round(res['Cc'], 3)
    0.465
    """
    s = np.asarray(stress, dtype=float)
    e = np.asarray(void_ratio, dtype=float)

    if len(s) != len(e):
        raise ValueError("stress and void_ratio must have the same length.")
    if len(s) < 3:
        raise ValueError("Need at least 3 load steps.")
    for v in s:
        check_positive(v, "stress")
    for v in e:
        check_non_negative(v, "void_ratio")

    log_s = np.log10(s)
    virgin = _virgin_loading(s)
    if len(virgin) < 3:
        raise ValueError(
            "Need at least 3 steps of increasing stress. Give the readings "
            "in the order of the test.")
    slopes = -np.diff(e[virgin]) / np.diff(log_s[virgin])

    Cc = float(max(slopes.max(), 0.0))
    Cr = _swelling_index(log_s, e)
    if Cr is None:
        Cr = float(slopes[0])

    return {
        "stress": s,
        "void_ratio": e,
        "Cc": Cc,
        "Cr": Cr,
    }


def preconsolidation(
    stress: Union[List[float], np.ndarray],
    void_ratio: Union[List[float], np.ndarray],
    method: str = "casagrande",
) -> Dict[str, float]:
    r"""
    Determine preconsolidation pressure from e–log(p) data.

    **Casagrande method** (default):

    1. Find the point of maximum curvature on the e–log p curve.
    2. Draw a horizontal line and a tangent at that point.
    3. Bisect the angle between them.
    4. The intersection of the bisector with the virgin compression
       line (VCL) gives :math:`p_c`.

    The VCL is the steepest segment between first-time loading steps. The
    curvature comes from a smooth curve fitted to the loading steps: two
    straight limbs with a rounded corner, whose steep limb is the VCL.
    Unloading and reloading steps are left out.

    Parameters
    ----------
    stress : array_like
        Effective vertical stress (kPa), > 0, in the order of the test.
    void_ratio : array_like
        Void ratio at each load step.
    method : {'casagrande'}, default ``'casagrande'``
        Extraction method.

    Returns
    -------
    dict
        ``'pc'`` : float — preconsolidation pressure (kPa).
        ``'method'`` : str.

    Raises
    ------
    ValueError
        If the curve has no clear bend, so that no value can be read.

    References
    ----------
    Casagrande (1936); Das (2021), Section 7.4.

    Examples
    --------
    >>> from geoeq.lab.consolidation import preconsolidation
    >>> stress = [25, 50, 100, 200, 400, 800]
    >>> e = [0.88, 0.86, 0.82, 0.74, 0.62, 0.48]
    >>> res = preconsolidation(stress, e)
    >>> 50 < res['pc'] < 200
    True
    """
    method = method.lower()
    if method != "casagrande":
        raise ValueError(f"Method '{method}' not supported. Use 'casagrande'.")

    s = np.asarray(stress, dtype=float)
    e = np.asarray(void_ratio, dtype=float)
    if len(s) != len(e):
        raise ValueError("stress and void_ratio must have the same length.")
    check_positive(s, "stress")
    keep = _virgin_loading(s)
    if len(keep) < 4:
        raise ValueError(
            "Need at least 4 data points of increasing stress for the "
            "Casagrande method. Give the readings in the order of the test.")
    x, e = np.log10(s[keep]), e[keep]

    # Virgin compression line: the steepest segment.
    slopes = np.diff(e) / np.diff(x)
    j = int(np.argmin(slopes))
    vcl_slope = slopes[j]
    vcl_intercept = e[j] - vcl_slope * x[j]
    if j == 0 or vcl_slope >= 0 or slopes[0] <= 0.8 * vcl_slope:
        raise ValueError(
            "The curve has no clear bend from recompression to virgin "
            "compression, so the preconsolidation pressure cannot be read.")

    # e = VCL - ds * k * ln(1 + exp((x0 - x) / k)): ds is the difference in
    # slope between the limbs, x0 the corner and k its roundness.
    from scipy.optimize import least_squares
    x_fit, e_fit = x[:j + 2], e[:j + 2]

    def misfit(p):
        ds, x0, k = p
        return (vcl_intercept + vcl_slope * x_fit
                - ds * k * np.logaddexp(0, (x0 - x_fit) / k) - e_fit)

    bounds = ([0.0, x[0], 0.03], [-vcl_slope, x_fit[-1], 1.0])
    fits = [least_squares(misfit, [-0.9 * vcl_slope, start, 0.1],
                          bounds=bounds)
            for start in (x_fit[1], x_fit.mean(), 0.5 * (x_fit[-2] + x_fit[-1]))]
    ds, x0, k = min(fits, key=lambda f: f.cost).x

    grid = np.linspace(x_fit[0], x_fit[-1], 2001)
    w = 1.0 / (1.0 + np.exp((grid - x0) / k))  # 1 on the flat limb, 0 on VCL
    e_1 = vcl_slope + ds * w
    e_2 = -ds * w * (1 - w) / k
    i_max = int(np.argmax(-e_2 / (1 + e_1 ** 2) ** 1.5))
    log_mc = grid[i_max]
    e_mc = (vcl_intercept + vcl_slope * log_mc
            - ds * k * np.logaddexp(0, (x0 - log_mc) / k))

    # Bisector of the tangent and the horizontal, and its crossing with VCL.
    bisector_slope = e_1[i_max] / 2.0
    log_pc = ((e_mc - bisector_slope * log_mc - vcl_intercept)
              / (vcl_slope - bisector_slope))
    pc = 10 ** log_pc

    return {
        "pc": float(pc),
        "method": method,
    }


def compression_index(
    method: str = "terzaghi",
    LL: Optional[float] = None,
    e0: Optional[float] = None,
    wn: Optional[float] = None,
    Gs: Optional[float] = None,
) -> float:
    r"""
    Estimate compression index :math:`C_c` from empirical correlations.

    Parameters
    ----------
    method : str, default ``'terzaghi'``
        Correlation to use:

        - ``'terzaghi'`` : :math:`C_c = 0.009 \,(LL - 10)` — Terzaghi & Peck (1967).
        - ``'skempton'`` : :math:`C_c = 0.007 \,(LL - 7)` — remolded clays.
        - ``'rendon'`` : :math:`C_c = 0.141\,G_s^{1.2}\,[(1+e_0)/G_s]^{2.38}` — Rendon-Herrero (1983).
        - ``'koppula'`` : :math:`C_c = 0.01 \, w_n` — Koppula (1981).
        - ``'nishida'`` : :math:`C_c = 1.15 \,(e_0 - 0.35)` — all clays.
        - ``'nagaraj'`` : :math:`C_c = 0.2343 \,(LL/100) \, G_s` — Nagaraj & Murthy (1986).
        - ``'hough'`` : :math:`C_c = 0.29 \,(e_0 - 0.27)` — inorganic silty clays.
    LL : float, optional
        Liquid limit (%). Required for ``terzaghi``, ``skempton``, ``nagaraj``.
    e0 : float, optional
        Initial void ratio. Required for ``nishida``, ``hough``, ``rendon``.
    wn : float, optional
        Natural water content (%). Required for ``koppula``.
    Gs : float, optional
        Specific gravity. Required for ``nagaraj``, ``rendon``.

    Returns
    -------
    float
        Estimated compression index :math:`C_c`.

    References
    ----------
    Das (2021), Table 7.3.

    Examples
    --------
    >>> from geoeq.lab.consolidation import compression_index
    >>> round(compression_index(method='terzaghi', LL=50), 3)
    0.36
    """
    method = method.lower()

    if method == "terzaghi":
        if LL is None:
            raise ValueError("LL is required for Terzaghi correlation.")
        return 0.009 * (LL - 10)
    elif method == "skempton":
        if LL is None:
            raise ValueError("LL is required for Skempton correlation.")
        return 0.007 * (LL - 7)
    elif method == "rendon":
        if e0 is None or Gs is None:
            raise ValueError(
                "e0 and Gs are required for Rendon-Herrero correlation. "
                "Cc = 0.01 wn is method='koppula'.")
        return 0.141 * Gs ** 1.2 * ((1 + e0) / Gs) ** 2.38
    elif method == "koppula":
        if wn is None:
            raise ValueError("wn is required for Koppula correlation.")
        return 0.01 * wn
    elif method == "nishida":
        if e0 is None:
            raise ValueError("e0 is required for Nishida correlation.")
        return 1.15 * (e0 - 0.35)
    elif method == "nagaraj":
        if LL is None or Gs is None:
            raise ValueError("LL and Gs are required for Nagaraj correlation.")
        return 0.2343 * (LL / 100.0) * Gs
    elif method == "hough":
        if e0 is None:
            raise ValueError("e0 is required for Hough correlation.")
        return 0.29 * (e0 - 0.27)
    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose from: terzaghi, skempton, "
            "rendon, koppula, nishida, nagaraj, hough."
        )


def _log_time_fit(t: np.ndarray, d: np.ndarray):
    """Casagrande's construction. Returns t50, d0 and d100."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import brentq
    x = np.log10(t)
    curve = PchipInterpolator(x, d)

    # d100: tangent at the steepest part meets the line through the tail.
    slopes = np.diff(d) / np.diff(x)
    j = int(np.argmax(slopes))
    for n in (3, 2):  # last three readings, or two if the third is too early
        tail_slope, tail_0 = np.polyfit(x[-n:], d[-n:], 1)
        if tail_slope <= 0.3 * slopes[j]:
            break
    else:
        raise ValueError(
            "The readings stop before the curve flattens on a log-time "
            "plot, so d100 cannot be found. Use method='root'.")
    x_100 = (d[j] - slopes[j] * x[j] - tail_0) / (tail_slope - slopes[j])
    d_100 = tail_0 + tail_slope * x_100

    # d0: early on, the deformation doubles when the time is four times as
    # long. Average over all pairs in the first half of consolidation.
    estimates = []
    for i in range(j + 1):
        d_4t = float(curve(x[i] + np.log10(4)))
        zero = 2 * d[i] - d_4t
        if d_4t - zero > 0.5 * (d_100 - zero):
            break
        estimates.append(zero)
    if not estimates:
        raise ValueError(
            "The first reading is too late to find d0 by the log-time "
            "method. Earlier readings are needed.")
    d_0 = float(np.mean(estimates))

    d_50 = 0.5 * (d_0 + d_100)
    after = int(np.argmax(d >= d_50))
    if after == 0:
        raise ValueError("The first reading is later than t50.")
    x_50 = brentq(lambda v: curve(v) - d_50, x[after - 1], x[after])
    return 10 ** x_50, d_0, float(d_100)


def _root_time_fit(t: np.ndarray, d: np.ndarray):
    """Taylor's construction. Returns t90, d0 and d90."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import brentq
    r = np.sqrt(t)
    curve = PchipInterpolator(r, d)
    d_0, d_100 = d[0], d[-1]
    for _ in range(50):
        # Straight early part: up to half of the consolidation.
        early = d - d_0 <= 0.5 * (d_100 - d_0)
        n = len(d) if early.all() else int(np.argmin(early))
        if n < 2:
            raise ValueError(
                "Too few early readings for the straight part of the "
                "root-time plot.")
        slope, zero = np.polyfit(r[:n], d[:n], 1)

        # The curve meets the line with 1.15 times larger abscissas at t90.
        def gap(v):
            return curve(v) - (zero + slope * v / 1.15)

        below = np.flatnonzero(gap(r[n:]) <= 0)
        if len(below) == 0:
            raise ValueError(
                "The readings stop before 90 % consolidation, so t90 "
                "cannot be found.")
        m = n + int(below[0])
        r_90 = brentq(gap, r[m - 1], r[m]) if gap(r[m - 1]) > 0 else r[m - 1]
        d_90 = float(curve(r_90))
        new_100 = zero + (d_90 - zero) / 0.9
        settled = np.isclose(zero, d_0) and np.isclose(new_100, d_100)
        d_0, d_100 = zero, new_100
        if settled:
            break
    return float(r_90 ** 2), float(d_0), d_90


def cv(
    time: Union[List[float], np.ndarray],
    deformation: Union[List[float], np.ndarray],
    method: str = "log",
    H_dr: float = 1.0,
) -> Dict[str, float]:
    r"""
    Compute the coefficient of consolidation :math:`c_v` from
    time–deformation data.

    **Log-time method** (Casagrande):

    .. math::

        c_v = \frac{T_{50} \cdot H_{dr}^2}{t_{50}}
        \qquad T_{50} = 0.197

    :math:`d_{100}` is where the tangent at the steepest part meets the line
    through the last two or three readings. :math:`d_0` follows from the early
    readings at times *t* and 4 *t*. The readings must continue until the
    curve flattens.

    **Root-time method** (Taylor):

    .. math::

        c_v = \frac{T_{90} \cdot H_{dr}^2}{t_{90}}
        \qquad T_{90} = 0.848

    :math:`t_{90}` is where the curve meets a line drawn from :math:`d_0`
    with abscissas 1.15 times those of the straight early part.

    Parameters
    ----------
    time : array_like
        Elapsed time (minutes). A reading at time 0 is not used: both
        methods find the corrected zero from the curve.
    deformation : array_like
        Dial reading or settlement (mm). Increasing = more compression.
    method : {'log', 'root'}, default ``'log'``
        ``'log'`` — Casagrande log-time; ``'root'`` — Taylor root-time.
    H_dr : float, default 1.0
        Drainage path length (cm). Half the specimen height for
        double drainage.

    Returns
    -------
    dict
        ``'cv'`` : float — coefficient of consolidation (cm²/min).
        ``'t50'`` or ``'t90'`` : float — time for 50% or 90% consolidation.
        ``'d0'`` : float — corrected zero reading.
        ``'d100'`` (log) or ``'d90'`` (root) : float.
        ``'method'`` : str.

    Raises
    ------
    ValueError
        If the readings do not allow the construction.

    References
    ----------
    Das (2021), Section 7.7, Eqs. 7.22, 7.23.

    Examples
    --------
    >>> from geoeq.lab.consolidation import cv
    >>> t = [0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240, 480, 1440]
    >>> d = [0.0, 0.05, 0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88, 0.95,
    ...      0.99, 1.02, 1.04, 1.06]
    >>> res = cv(t, d, method='log', H_dr=1.0)
    >>> res['cv'] > 0
    True
    """
    t = np.asarray(time, dtype=float)
    d = np.asarray(deformation, dtype=float)
    method = method.lower()

    if len(t) != len(d):
        raise ValueError("time and deformation must have the same length.")
    if len(t) < 5:
        raise ValueError("Need at least 5 data points.")
    check_positive(H_dr, "H_dr")
    check_non_negative(t, "time")

    idx = np.argsort(t)
    idx = idx[t[idx] > 0]
    t = t[idx]
    d = d[idx]
    if len(t) < 5:
        raise ValueError("Need at least 5 data points after time 0.")
    if np.any(np.diff(t) == 0):
        raise ValueError("Each time may be given only once.")
    if d[-1] <= d[0]:
        raise ValueError(
            "deformation must increase with time (more = more compression).")

    if method == "log":
        t_50, d_0, d_100 = _log_time_fit(t, d)
        return {
            "cv": float(0.197 * H_dr ** 2 / t_50),
            "t50": float(t_50),
            "d0": d_0,
            "d100": d_100,
            "method": "log",
        }

    elif method == "root":
        t_90, d_0, d_90 = _root_time_fit(t, d)
        return {
            "cv": float(0.848 * H_dr ** 2 / t_90),
            "t90": t_90,
            "d0": d_0,
            "d90": d_90,
            "method": "root",
        }

    else:
        raise ValueError(f"method must be 'log' or 'root', got '{method}'.")


def oedometer_plot(
    stress: Union[List[float], np.ndarray],
    void_ratio: Union[List[float], np.ndarray],
    show_pc: bool = True,
    ax=None,
    save_as: Optional[str] = None,
) -> Dict:
    r"""
    Plot e–log(σ') curve from oedometer test data.

    Parameters
    ----------
    stress : array_like
        Effective vertical stress (kPa).
    void_ratio : array_like
        Void ratio at each load step.
    show_pc : bool, default True
        If True, estimate and mark the preconsolidation pressure.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    save_as : str, optional
        File path to save figure.

    Returns
    -------
    dict
        ``'Cc'``, ``'Cr'``, ``'pc'`` (if show_pc and the curve has a
        clear bend), ``'ax'``.

    Examples
    --------
    >>> from geoeq.lab.consolidation import oedometer_plot
    >>> res = oedometer_plot([25, 50, 100, 200, 400, 800],
    ...                     [0.88, 0.86, 0.82, 0.74, 0.62, 0.48])
    """
    import matplotlib.pyplot as plt

    s = np.asarray(stress, dtype=float)
    e = np.asarray(void_ratio, dtype=float)

    oed = oedometer(s, e)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.get_figure()

    ax.plot(s, e, "bo-", markersize=6, linewidth=1.5, label="Test data")
    ax.set_xscale("log")
    ax.set_xlabel("Effective Stress σ' (kPa)", fontweight="bold")
    ax.set_ylabel("Void Ratio e", fontweight="bold")
    ax.set_title("Oedometer Test — e vs log(σ')", fontweight="bold")
    ax.grid(True, which="both", alpha=0.3)
    ax.invert_yaxis()

    info_lines = [
        f"$C_c$ = {oed['Cc']:.3f}",
        f"$C_r$ = {oed['Cr']:.3f}",
    ]

    result = {
        "Cc": oed["Cc"],
        "Cr": oed["Cr"],
        "ax": ax,
    }

    if show_pc and len(s) >= 4:
        try:
            pc_res = preconsolidation(s, e)
            pc = pc_res["pc"]
            ax.axvline(pc, color="red", linestyle="--", alpha=0.7,
                       label=f"$p_c$ = {pc:.0f} kPa")
            info_lines.append(f"$p_c$ = {pc:.0f} kPa")
            result["pc"] = pc
        except ValueError:  # no clear bend: leave pc out
            pass

    ax.text(0.97, 0.97, "\n".join(info_lines), transform=ax.transAxes,
            fontsize=10, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"))

    ax.legend(fontsize=9)

    if save_as:
        plt.savefig(save_as, bbox_inches="tight", dpi=300)

    return result


def cv_plot(
    time: Union[List[float], np.ndarray],
    deformation: Union[List[float], np.ndarray],
    method: str = "log",
    H_dr: float = 1.0,
    ax=None,
    save_as: Optional[str] = None,
) -> Dict:
    r"""
    Plot time–deformation data and determine :math:`c_v`.

    For ``method='log'``, x-axis is log(time); for ``method='root'``,
    x-axis is √time.

    Parameters
    ----------
    time : array_like
        Elapsed time (minutes).
    deformation : array_like
        Dial reading / settlement (mm).
    method : {'log', 'root'}, default ``'log'``
    H_dr : float, default 1.0
        Drainage path (cm).
    ax : matplotlib.axes.Axes, optional
    save_as : str, optional

    Returns
    -------
    dict
        ``'cv'``, ``'ax'``, and ``'t50'`` or ``'t90'``.

    Examples
    --------
    >>> from geoeq.lab.consolidation import cv_plot
    >>> t = [0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240, 480, 1440]
    >>> d = [0.0, 0.05, 0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88, 0.95,
    ...      0.99, 1.02, 1.04, 1.06]
    >>> res = cv_plot(t, d, method='log', H_dr=1.0)
    """
    import matplotlib.pyplot as plt

    t = np.asarray(time, dtype=float)
    d = np.asarray(deformation, dtype=float)
    result = cv(t, d, method=method, H_dr=H_dr)

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
    else:
        fig = ax.get_figure()

    idx = np.argsort(t)
    t_sorted = t[idx]
    d_sorted = d[idx]

    if result["method"] == "log":
        ax.plot(t_sorted, d_sorted, "bo-", markersize=5, linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlabel("Time (min) — log scale", fontweight="bold")
        t_mark = result["t50"]
        ax.axvline(t_mark, color="red", linestyle="--", alpha=0.7,
                   label=f"$t_{{50}}$ = {t_mark:.2f} min")
    else:
        ax.plot(np.sqrt(t_sorted), d_sorted, "bo-", markersize=5, linewidth=1.2)
        ax.set_xlabel("√Time (√min)", fontweight="bold")
        t_mark = result["t90"]
        ax.axvline(np.sqrt(t_mark), color="red", linestyle="--", alpha=0.7,
                   label=f"$t_{{90}}$ = {t_mark:.2f} min")

    ax.set_ylabel("Deformation (mm)", fontweight="bold")
    ax.set_title(f"Consolidation — {'Log-Time' if result['method'] == 'log' else 'Root-Time'} Method",
                 fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax.text(0.97, 0.03, f"$c_v$ = {result['cv']:.4f} cm²/min",
            transform=ax.transAxes, fontsize=10, va="bottom", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray"))

    if save_as:
        plt.savefig(save_as, bbox_inches="tight", dpi=300)

    result["ax"] = ax
    return result
