"""
Retaining-wall stability (gravity / cantilever) and sheet piles.

Standard FS calculations for overturning, sliding, and bearing
under known driving forces and resisting moments. For sheet piles,
implements Blum's simplified method for a cantilever wall.

References
----------
* Das (2014). *Principles of Foundation Engineering*, Ch. 8.
* Bowles, J. E. (1996). *Foundation Analysis and Design* (5th ed.).
* Blum, H. (1931). "Einspannungsverhaltnisse bei Bohlwerken." Berlin.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from geoeq.core.constants import GAMMA_WATER
from geoeq.core.validation import check_positive, check_non_negative
from geoeq.design.earth_pressure import Ka, Kp, _cut_tension, _resultant


def wall_overturning(
    resisting_moments: Sequence[float],
    driving_moments: Sequence[float],
) -> dict:
    """Factor of safety against overturning.

        FS_overturning = sum(M_R) / sum(M_O)

    Returns dict with totals and FS.

    Reference
    ---------
    Das (2014) Eq. 8.4.
    """
    M_R = float(np.sum(np.atleast_1d(resisting_moments)))
    M_O = float(np.sum(np.atleast_1d(driving_moments)))
    if M_O <= 0:
        raise ValueError("Total driving moment must be > 0.")
    return {"M_resisting": M_R, "M_driving": M_O, "FS": M_R / M_O}


def wall_sliding(
    horizontal_forces: Sequence[float],
    vertical_forces: Sequence[float],
    mu: float = None, delta: float = None,
    c_base: float = 0.0, B: float = None, Pp: float = 0.0,
) -> dict:
    """Factor of safety against sliding at the wall base.

        FS_sliding = (sum_V * tan(delta) + c_a * B + Pp) / sum_H

    Parameters
    ----------
    horizontal_forces : sequence
        Forces pushing the wall horizontally (kN/m of wall).
    vertical_forces : sequence
        Vertical forces resisting sliding (kN/m of wall).
    mu : float, optional
        Coefficient of friction between base and soil. If given, used as
        tan(delta). Otherwise computed from ``delta``.
    delta : float, optional
        Base friction angle (degrees).
    c_base : float
        Cohesion at base (kPa). Typically c_a ~ 0.5 to 2/3 of c'.
    B : float
        Base width (m). Required if c_base > 0.
    Pp : float
        Passive resistance at the toe (kN/m). Default 0.

    Reference
    ---------
    Das (2014) Eq. 8.6.
    """
    H = float(np.sum(np.atleast_1d(horizontal_forces)))
    V = float(np.sum(np.atleast_1d(vertical_forces)))
    check_positive(H, "sum(H)")
    if mu is None:
        if delta is None:
            raise ValueError("Provide mu or delta.")
        mu = np.tan(np.radians(delta))
    R_friction = V * mu
    R_cohesion = c_base * B if (c_base > 0 and B) else 0.0
    R_total = R_friction + R_cohesion + Pp
    return {
        "sum_V": V, "sum_H": H,
        "R_friction": R_friction, "R_cohesion": R_cohesion,
        "Pp": Pp, "R_total": R_total, "FS": R_total / H,
    }


def wall_bearing(
    V: float, M_net: float, B: float, q_ult: float = None,
) -> dict:
    """Bearing-pressure distribution under a wall foundation.

    Computes the eccentricity ``e``, maximum and minimum toe pressures,
    and -- if ``q_ult`` is given -- FS_bearing = q_ult / q_max.

    Parameters
    ----------
    V : float
        Total vertical load (kN/m).
    M_net : float
        Net moment about the centreline of the base (kN.m/m).
        Positive = overturning sense.
    B : float
        Base width (m).
    q_ult : float, optional
        Ultimate bearing capacity (kPa). If given, returns FS.

    Returns
    -------
    dict
        ``{'e', 'q_max', 'q_min', 'q_ult', 'FS', 'within_kern'}``.

    Raises
    ------
    ValueError
        If ``e >= B/2``: the resultant falls outside the base, so no
        pressure distribution can balance it and the wall overturns.

    Reference
    ---------
    Das (2014) Eq. 8.8-8.10.
    """
    check_positive(V, "V")
    check_positive(B, "B")
    e = abs(M_net) / V
    if e >= B / 2:
        raise ValueError(
            f"The resultant falls outside the base (e = {e:.3g} m, "
            f"B/2 = {B / 2:.3g} m): the wall overturns.")
    in_kern = e <= B / 6
    if in_kern:
        q_max = (V / B) * (1 + 6 * e / B)
        q_min = (V / B) * (1 - 6 * e / B)
    else:
        # Triangular distribution -- only 3*(B/2 - e) of the base is in contact.
        q_max = (4 * V) / (3 * (B - 2 * e))
        q_min = 0.0
    out = {"e": float(e), "q_max": float(q_max), "q_min": float(q_min),
           "within_kern": bool(in_kern)}
    if q_ult is not None:
        check_positive(q_ult, "q_ult")
        out["q_ult"] = float(q_ult)
        out["FS"] = float(q_ult / q_max)
    return out


# -----------------------------------------------------------------
# Cantilever sheet pile (Blum's simplified method)
# -----------------------------------------------------------------
def sheet_pile(
    gamma: float, H: float, phi: float, c: float = 0.0,
    gamma_sub: float = None, water_table: float = None,
    kind: str = "cantilever",
) -> dict:
    """Embedment depth of a cantilever sheet pile by Blum's method.

    The wall is taken to rotate about its toe. ``D_theory`` is the
    embedment at which the moment of the passive pressure in front of the
    wall balances the active (and water) pressure behind it, both about the
    toe and with no safety factor on soil strength:

        active :  Ka * sigma'_v - 2 c sqrt(Ka)   (not less than zero)
        passive:  Kp * sigma'_v + 2 c sqrt(Kp)

    For dry cohesionless soil this reduces to

        D_theory = H / ((Kp / Ka)^(1/3) - 1)

    The design depth is D = 1.3 * D_theory, which allows for the force at
    the toe that the simplified method leaves out.

    Parameters
    ----------
    gamma : float
        Unit weight of the soil above the water table (kN/m^3).
    H : float
        Free height above the dredge line (m).
    phi : float
        Friction angle (degrees).
    c : float
        Cohesion (kPa), using Bell's solution.
    gamma_sub : float, optional
        Submerged unit weight below the water table (kN/m^3).
        Default gamma - gamma_w. Only valid with ``water_table``.
    water_table : float, optional
        Depth of the water table behind the wall, from the top (m). In
        front, water stands at the same level but not above the dredge
        line. Pressures are hydrostatic on both sides (no seepage relief).
    kind : str
        'cantilever' (only currently supported).

    Returns
    -------
    dict
        ``{'D_theory', 'D_design', 'Ka', 'Kp', 'method'}``. The depths are 0
        if nothing pushes on the free height (high cohesion, no water).

    Reference
    ---------
    Blum (1931); Das (2014) Ch. 14.
    """
    check_positive(gamma, "gamma")
    check_positive(H, "H")
    check_non_negative(c, "c")
    if kind.lower() != "cantilever":
        raise NotImplementedError("Only 'cantilever' is implemented.")
    if water_table is None:
        if gamma_sub is not None:
            raise ValueError("gamma_sub needs water_table.")
        z_w = np.inf
    else:
        check_non_negative(water_table, "water_table")
        z_w = float(water_table)
    if gamma_sub is None:
        gamma_sub = gamma - GAMMA_WATER
    if np.isfinite(z_w):
        check_positive(gamma_sub, "gamma_sub")
    Ka_ = Ka(phi)
    Kp_ = Kp(phi)
    z_wf = max(z_w, H)  # water level in front of the wall

    def sigma_v(depth, dry):
        """Effective vertical stress, ``dry`` metres of it above water."""
        above = min(depth, dry)
        return gamma * above + gamma_sub * (depth - above)

    def p_active(z):
        return Ka_ * sigma_v(z, z_w) - 2 * c * np.sqrt(Ka_)

    def p_passive(z):
        return Kp_ * sigma_v(z - H, z_wf - H) + 2 * c * np.sqrt(Kp_)

    def net_moment(D):
        """Driving minus resisting moment about the toe."""
        toe = H + D
        # Active side, with the tension zone cut off where p = 0.
        nodes = sorted({0.0, toe} | ({z_w} if z_w < toe else set()))
        z_act, p_act = _cut_tension(nodes, [p_active(z) for z in nodes])
        _, drive = _resultant(z_act, p_act, toe)
        z_pas = sorted({H, toe} | ({z_wf} if H < z_wf < toe else set()))
        _, resist = _resultant(z_pas, [p_passive(z) for z in z_pas], toe)
        if z_w < toe:
            drive += GAMMA_WATER * (toe - z_w) ** 3 / 6
        if z_wf < toe:
            resist += GAMMA_WATER * (toe - z_wf) ** 3 / 6
        return drive - resist

    if net_moment(0.0) <= 0:
        D_theory = 0.0
    else:
        hi = H
        while net_moment(hi) > 0:
            hi *= 2
            if hi > 1000 * H:
                raise ValueError(
                    "No embedment depth gives equilibrium for this soil.")
        from scipy.optimize import brentq
        D_theory = brentq(net_moment, 0.0, hi)
    return {
        "Ka": float(Ka_), "Kp": float(Kp_),
        "D_theory": float(D_theory),
        "D_design": float(1.3 * D_theory),
        "method": "Blum cantilever (approximate)",
    }
