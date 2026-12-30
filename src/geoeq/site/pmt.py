r"""
Pressuremeter Test (PMT) — Ménard pressuremeter interpretation.

Functions
---------
pmt_parameters
    Extract pressuremeter modulus Em and limit pressure pL.
pmt_modulus
    Young's modulus from pressuremeter modulus.
pmt_su
    Undrained shear strength from limit pressure.
pmt_bearing
    Ultimate bearing capacity from PMT.
pmt_settlement
    Settlement estimate from PMT data (Ménard method).
pmt_ko
    At-rest earth pressure coefficient from PMT.

References
----------
Ménard, L. (1956). An apparatus for measuring the strength of soils in
    place. M.Sc. Thesis, University of Illinois.
Briaud, J.-L. (1992). *The Pressuremeter*. Balkema.
Baguelin, F., Jézéquel, J.-F. & Shields, D. H. (1978). *The
    Pressuremeter and Foundation Engineering*. Trans Tech Publications.
Clarke, B. G. (1995). *Pressuremeters in Geotechnical Design*. Blackie
    Academic.
"""

from typing import Dict, Optional, Union
import numpy as np
from geoeq.core.validation import check_positive, check_non_negative


def pmt_parameters(
    pressure: Union[list, np.ndarray],
    volume: Union[list, np.ndarray],
    V0: float = 535.0,
    elastic_range: Optional[tuple] = None,
) -> Dict[str, float]:
    r"""
    Extract pressuremeter modulus Em and limit pressure pL from the
    pressure–volume curve.

    The pseudo-elastic phase is the stiffest part of the curve, where each
    pressure step injects the least volume: after the probe has reached the
    borehole wall and before the soil creeps.  The pressuremeter modulus is:

    .. math::

        E_m = 2\,(1+\nu)\,(V_0 + V_m)\,\frac{\Delta p}{\Delta V}

    where :math:`V_0` is the initial probe volume, :math:`V_m` is the
    mid-volume of the linear phase, :math:`\Delta p / \Delta V` is
    the slope of the linear portion, and ν = 0.33.

    The limit pressure :math:`p_L` is the pressure at which the
    cavity has doubled its initial volume :math:`V_0 + v_1`, with
    :math:`v_1` the volume at the start of the elastic phase.  The reading
    is then :math:`V_0 + 2 v_1`, usually about 700 cm³.  If the test stops
    earlier, the last readings beyond the creep pressure are extended as a
    straight line of p against 1/v (Ménard's method).

    Parameters
    ----------
    pressure : array_like
        Applied pressures (kPa), increasing, corrected for the membrane
        and the water head. Leave out unload–reload loops.
    volume : array_like
        Corresponding injected volumes (cm³).
    V0 : float, default 535
        Volume of the measuring cell at rest (cm³): 535 for EX, AX and BX
        probes, 790 for NX.
    elastic_range : tuple of float, optional
        Your own ``(p0, pf)`` in kPa. Default: found from the readings.

    Returns
    -------
    dict
        ``'Em'`` : float — Pressuremeter modulus (kPa).
        ``'pL'`` : float — Limit pressure (kPa); nan if the volume was not
        reached and fewer than two readings lie beyond ``pf``.
        ``'pL_extrapolated'`` : bool — True if ``pL`` was not reached.
        ``'p0'`` : float — Initial pressure (kPa) at start of elastic phase.
        ``'pf'`` : float — Creep pressure (kPa) at end of elastic phase.

    Notes
    -----
    * The elastic phase starts from the two neighbouring steps with the
      least volume per pressure, and grows while the next step takes at most
      1.5 times as much.  Check it on the curve, or give ``elastic_range``.

    References
    ----------
    Ménard, L. (1975). Interpretation and application of pressuremeter test
    results. *Sols Soils*, 26.

    Examples
    --------
    >>> from geoeq.site.pmt import pmt_parameters
    >>> p = [0, 50, 100, 200, 300, 400, 500, 600, 700, 800]
    >>> v = [0, 20, 40, 60, 80, 110, 160, 240, 370, 600]
    >>> res = pmt_parameters(p, v)
    >>> res['p0'], res['pf'], round(res['Em'])
    (100.0, 400.0, 7055)
    """
    p = np.asarray(pressure, dtype=float)
    v = np.asarray(volume, dtype=float)
    if len(p) != len(v):
        raise ValueError("pressure and volume must have the same length.")
    if len(p) < 4:
        raise ValueError("Need at least 4 data points.")

    check_positive(V0, "V0")
    if np.any(np.diff(p) <= 0) or np.any(np.diff(v) < 0):
        raise ValueError(
            "pressure must increase and volume must not fall from one "
            "reading to the next. Leave out unload-reload loops.")

    if elastic_range is None:
        i0, i1 = _elastic_phase(p, v)
    else:
        lo, hi = elastic_range
        inside = np.flatnonzero((p >= lo) & (p <= hi))
        if len(inside) < 2:
            raise ValueError("elastic_range holds fewer than two readings.")
        i0, i1 = inside[0], inside[-1]
    if v[i1] <= v[i0]:
        raise ValueError("The volume does not grow in the elastic phase.")

    nu = 0.33
    dv_dp = np.polyfit(p[i0:i1 + 1], v[i0:i1 + 1], 1)[0]
    Vm = (v[i0] + v[i1]) / 2.0
    Em = 2.0 * (1.0 + nu) * (V0 + Vm) / dv_dp

    V_limit = V0 + 2.0 * v[i0]
    extrapolated = bool(v[-1] < V_limit)
    if not extrapolated:
        pL = float(np.interp(V_limit, v, p))
    elif len(p) - 1 - i1 >= 2:
        last = slice(max(i1 + 1, len(p) - 3), None)
        slope = np.polyfit(1.0 / v[last], p[last], 1)[0]
        pL = float(p[-1] + slope * (1.0 / V_limit - 1.0 / v[-1]))
    else:
        pL = float("nan")

    return {
        "Em": float(Em),
        "pL": pL,
        "p0": float(p[i0]),
        "pf": float(p[i1]),
        "pL_extrapolated": extrapolated,
    }


def _elastic_phase(p: np.ndarray, v: np.ndarray):
    """First and last reading of the stiffest run of steps."""
    dp, dv = np.diff(p), np.diff(v)
    pair = (dv[:-1] + dv[1:]) / (dp[:-1] + dp[1:])
    first = int(np.argmin(pair))
    last = first + 1
    limit = 1.5 * pair[first]
    flex = dv / dp
    while first > 0 and flex[first - 1] <= limit:
        first -= 1
    while last < len(flex) - 1 and flex[last + 1] <= limit:
        last += 1
    return first, last + 1


def pmt_modulus(
    Em: float,
    alpha: float = 0.5,
) -> float:
    r"""
    Young's modulus from pressuremeter modulus.

    .. math::

        E = \frac{E_m}{\alpha}

    Parameters
    ----------
    Em : float
        Pressuremeter modulus (kPa).
    alpha : float, default 0.5
        Rheological coefficient (Ménard, 1975).

        ================ ===== ===== ===== ================
        State            Clay  Silt  Sand  Sand and gravel
        ================ ===== ===== ===== ================
        Overconsolidated 1     2/3   1/2   1/3
        Normally cons.   2/3   1/2   1/3   1/4
        Weathered        1/2   1/2   1/3   1/4
        ================ ===== ===== ===== ================

        Peat 1. Rock 1/3 (very fractured), 1/2 (normal), 2/3 (slightly
        fractured or very weathered).

    Returns
    -------
    float
        Young's modulus E (kPa).

    References
    ----------
    Ménard (1975), *Sols Soils*, 26.

    Examples
    --------
    >>> from geoeq.site.pmt import pmt_modulus
    >>> pmt_modulus(Em=15000, alpha=0.5)
    30000.0
    """
    check_positive(Em, "Em")
    check_positive(alpha, "alpha")
    return float(Em / alpha)


def pmt_su(
    pL: float,
    p0: float,
    sigma_h0: float = 0.0,
    method: str = "baguelin",
) -> float:
    r"""
    Undrained shear strength from pressuremeter limit pressure.

    With the net limit pressure :math:`p_L^* = p_L - \sigma_{h0}` (kPa):

    - ``'baguelin'`` : :math:`S_u = 0.67\,p_L^{*\,0.75}`, the FHWA fit to
      the data of Baguelin et al. (1978).  :math:`p_L^*/S_u` grows from
      about 5.5 in soft clay to 10 in stiff clay.
    - ``'menard'`` : :math:`S_u = p_L^* / 5.5` (Ménard, 1970).  Too high in
      stiff clay: 1.3 times the other at :math:`p_L^*` = 500 kPa, 1.7 times
      at 1500 kPa.

    Parameters
    ----------
    pL : float
        Limit pressure (kPa).
    p0 : float
        Initial pressure / in-situ horizontal stress (kPa).
    sigma_h0 : float, default 0.0
        In-situ total horizontal stress (kPa).  If given, it is used in
        place of ``p0``.
    method : str, default ``'baguelin'``
        ``'baguelin'`` or ``'menard'``.

    Returns
    -------
    float
        Undrained shear strength Su (kPa).

    References
    ----------
    Briaud, J.-L. (1989). The Pressuremeter Test for Highway Applications.
    FHWA, Section 6.1; Baguelin et al. (1978).

    Examples
    --------
    >>> from geoeq.site.pmt import pmt_su
    >>> round(pmt_su(pL=600, p0=100), 1)
    70.8
    >>> round(pmt_su(pL=600, p0=100, method='menard'), 1)
    90.9
    """
    check_positive(pL, "pL")
    check_non_negative(p0, "p0")
    check_non_negative(sigma_h0, "sigma_h0")

    net = max(pL - (sigma_h0 if sigma_h0 > 0 else p0), 0.0)
    method = method.lower()
    if method == "baguelin":
        return float(0.67 * net ** 0.75)
    if method == "menard":
        return float(net / 5.5)
    raise ValueError("method must be 'baguelin' or 'menard'.")


# Fascicule 62-V (1993), Table 1: kp = a [1 + b (0.6 + 0.4 B/L) De/B].
_KP = {
    "clay": {"A": (0.8, 0.25), "B": (0.8, 0.35), "C": (0.8, 0.50)},
    "silt": {"A": (0.8, 0.25), "B": (0.8, 0.35)},
    "sand": {"A": (1.0, 0.35), "B": (1.0, 0.50), "C": (1.0, 0.80)},
    "chalk": {"A": (0.8, 0.25), "B": (1.3, 0.27), "C": (1.3, 0.27)},
    "marl": {"A": (1.0, 0.27), "B": (1.0, 0.27)},
    "rock": {"A": (1.0, 0.27), "B": (1.0, 0.27)},
}
_KP["gravel"] = _KP["sand"]
# Table 2: limit pressure (kPa) where categories B and C start.
_KP_START = {
    "clay": (1200, 2500), "silt": (1200,), "sand": (1000, 2500),
    "gravel": (1000, 2500), "chalk": (1000, 3000), "marl": (4500,),
    "rock": (4500,),
}


def pmt_bearing(
    pL: float,
    p0: float,
    sigma_v: float,
    shape: str = "strip",
    soil: Optional[str] = None,
    De: float = 0.0,
    B: Optional[float] = None,
    L: Optional[float] = None,
    category: Optional[str] = None,
) -> Dict[str, float]:
    r"""
    Ultimate bearing capacity from pressuremeter data (Ménard method).

    .. math::

        q_u = \sigma_{v0} + k_p \,(p_L - p_0)
        \qquad
        k_p = a\left[1 + b\left(0.6 + 0.4\frac{B}{L}\right)
              \frac{D_e}{B}\right]

    ================= ========= ==== =====
    Soil              Category  a    b
    ================= ========= ==== =====
    Clay, silt        A soft    0.8  0.25
    Clay, silt        B stiff   0.8  0.35
    Clay              C hard    0.8  0.50
    Sand, gravel      A loose   1.0  0.35
    Sand, gravel      B medium  1.0  0.50
    Sand, gravel      C dense   1.0  0.80
    Chalk             A soft    0.8  0.25
    Chalk             B, C      1.3  0.27
    Marl, weak rock   A, B      1.0  0.27
    ================= ========= ==== =====

    Parameters
    ----------
    pL : float
        (Equivalent) limit pressure (kPa).
    p0 : float
        Horizontal total stress at rest (kPa).
    sigma_v : float
        Overburden stress at foundation level (kPa).
    shape : str, default ``'strip'``
        ``'strip'``, ``'square'``, ``'circle'`` or ``'rectangle'`` (needs
        ``B`` and ``L``).
    soil : str
        ``'clay'``, ``'silt'``, ``'sand'``, ``'gravel'``, ``'chalk'``,
        ``'marl'`` or ``'rock'`` (weathered). Required.
    De : float, default 0
        Equivalent embedment depth (m). Zero is a footing on the surface,
        with the lowest kp.
    B, L : float, optional
        Width and length (m). ``B`` is needed when ``De`` > 0.
    category : str, optional
        ``'A'``, ``'B'`` or ``'C'``. Default: from ``pL``. Between two of the
        code's ranges the lower category is taken.

    Returns
    -------
    dict
        ``'qu'`` : float — Ultimate bearing capacity (kPa).
        ``'net_limit_pressure'`` : float — pL* = pL - p0 (kPa).
        ``'k'`` : float — Bearing factor used.
        ``'category'`` : str — Soil category used.

    References
    ----------
    MELT (1993). Fascicule 62, Titre V; tables as given by Frank, R. (2009),
    "Design of foundations in France with the use of Ménard pressuremeter
    tests", Barcelona.

    Examples
    --------
    >>> from geoeq.site.pmt import pmt_bearing
    >>> res = pmt_bearing(pL=800, p0=100, sigma_v=50, shape='square',
    ...                   soil='clay', De=1.0, B=2.0)
    >>> round(res['k'], 3), round(res['qu'], 1)
    (0.9, 680.0)
    """
    check_positive(pL, "pL")
    check_non_negative(p0, "p0")
    check_non_negative(sigma_v, "sigma_v")
    check_non_negative(De, "De")
    if pL <= p0:
        raise ValueError("pL must be above p0.")

    shape_l = shape.lower()
    if shape_l in ("strip", "continuous"):
        ratio = 0.0
    elif shape_l in ("square", "circle", "circular"):
        ratio = 1.0
    elif shape_l in ("rectangle", "rectangular"):
        if B is None or L is None:
            raise ValueError("A rectangle needs B and L.")
        check_positive(B, "B")
        check_positive(L, "L")
        B, L = min(B, L), max(B, L)
        ratio = B / L
    else:
        raise ValueError(
            f"Unknown shape '{shape}'. "
            "Choose: strip, square, circle, rectangle.")

    soil_l = str(soil).lower()
    if soil_l not in _KP:
        raise ValueError("soil is required. Choose: " + ", ".join(_KP) + ".")
    if category is None:
        category = "ABC"[sum(pL >= s for s in _KP_START[soil_l])]
    category = category.upper()
    if category not in _KP[soil_l]:
        raise ValueError(f"No category '{category}' for {soil_l}.")
    a, b = _KP[soil_l][category]

    depth = 0.0
    if De > 0:
        if B is None:
            raise ValueError("B is needed when De > 0.")
        check_positive(B, "B")
        depth = De / B
        if depth > 1.5:
            raise ValueError(
                "The factor is for shallow foundations, De/B up to 1.5.")
    k = a * (1 + b * (0.6 + 0.4 * ratio) * depth)

    pL_star = pL - p0
    return {
        "qu": float(sigma_v + k * pL_star),
        "net_limit_pressure": float(pL_star),
        "k": float(k),
        "category": category,
    }


def pmt_settlement(
    q: float,
    B: float,
    Em: float,
    alpha: float = 0.5,
    shape: str = "circle",
    B0: float = 0.6,
    De: float = 0.0,
) -> float:
    r"""
    Settlement from Ménard pressuremeter method.

    .. math::

        s = \frac{q}{9\,E_m}\left[2\,B_0
            \left(\lambda_d\,\frac{B}{B_0}\right)^{\!\alpha}
            + \alpha\,\lambda_c\,B\right]

    The first term is the deviatoric part and the second the spherical
    part. The shape factors are:

    ========== ========= =========
    Shape      λ_d       λ_c
    ========== ========= =========
    circle     1.00      1.00
    square     1.12      1.10
    strip      2.65      1.50
    ========== ========= =========

    ``strip`` is the tabulated value for L/B = 20.

    The formula is for an embedment of at least B. Ménard adds 10 % at B/2
    and 20 % at the surface; in between it is interpolated.

    Parameters
    ----------
    q : float
        Net applied pressure (kPa).
    B : float
        Foundation width or diameter (m).
    Em : float
        Pressuremeter modulus (kPa).
    alpha : float, default 0.5
        Rheological coefficient; table in :func:`pmt_modulus`.
    shape : str, default ``'circle'``
        ``'circle'``, ``'square'`` or ``'strip'``.
    B0 : float, default 0.6
        Reference width (m) = 0.60 m = 60 cm.
    De : float, default 0
        (Equivalent) embedment depth (m). Zero is a footing on the surface.

    Returns
    -------
    float
        Settlement (m).

    References
    ----------
    Ménard (1975), *Sols Soils*, 26, Section 4.2.

    Examples
    --------
    >>> from geoeq.site.pmt import pmt_settlement
    >>> round(pmt_settlement(q=150, B=2.0, Em=15000, De=2.0) * 1000, 1)
    3.5
    >>> round(pmt_settlement(q=150, B=2.0, Em=15000) * 1000, 1)
    4.3
    """
    check_positive(q, "q")
    check_positive(B, "B")
    check_positive(Em, "Em")
    check_positive(alpha, "alpha")
    check_non_negative(De, "De")

    shape_l = shape.lower()
    factors = {"circle": (1.0, 1.0), "square": (1.12, 1.10),
               "strip": (2.65, 1.50)}
    if shape_l not in factors:
        raise ValueError(
            f"Unknown shape '{shape}'. Choose: circle, square, strip.")
    lam_d, lam_c = factors[shape_l]

    # Deviatoric component
    s_d = (2.0 * q * B0) / (9.0 * Em) * (lam_d * B / B0) ** alpha
    # Spherical component
    s_s = (q * alpha * lam_c * B) / (9.0 * Em)

    # Less than one width of embedment
    shallow = 1.2 - 0.2 * min(De / B, 1.0)

    return float(shallow * (s_d + s_s))


def pmt_ko(
    p0: float,
    sigma_v: float,
    u0: float = 0.0,
) -> float:
    r"""
    At-rest earth pressure coefficient from PMT initial pressure.

    .. math::

        K_0 = \frac{p_0 - u_0}{\sigma'_{v0}}

    Parameters
    ----------
    p0 : float
        In-situ horizontal stress from PMT (kPa).
    sigma_v : float
        Total vertical stress (kPa).
    u0 : float, default 0.0
        Pore water pressure (kPa).

    Returns
    -------
    float
        Coefficient of earth pressure at rest K₀.

    Examples
    --------
    >>> from geoeq.site.pmt import pmt_ko
    >>> pmt_ko(p0=80, sigma_v=150, u0=30)
    0.4166666666666667
    """
    check_non_negative(p0, "p0")
    check_positive(sigma_v, "sigma_v")
    check_non_negative(u0, "u0")

    sigma_v_eff = sigma_v - u0
    if sigma_v_eff <= 0:
        raise ValueError("Effective vertical stress must be positive.")

    return float((p0 - u0) / sigma_v_eff)
