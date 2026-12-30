"""
Pile design -- axial capacity, skin friction, group efficiency, settlement.

The pile *interpretation* methods (Davisson, Chin, Hansen 80%, etc.) for
processing measured load tests live in ``ge.site.pile_load``. This module
is the design side: predicting capacity from soil properties.

References
----------
* Meyerhof, G. G. (1976). "Bearing capacity and settlement of pile
  foundations." *J. Geotech. Eng. Div.*, ASCE, 102(GT3), 197-228.
* American Petroleum Institute (1993). *Recommended Practice for Planning,
  Designing and Constructing Fixed Offshore Platforms*, RP 2A.
* Vijayvergiya, V. N., Focht, J. A. (1972). "A new way to predict capacity
  of piles in clay." OTC Paper 1718.
* Burland, J. B. (1973). "Shaft friction of piles in clay -- a simple
  fundamental approach." *Ground Engineering*, 6(3), 30-42.
* Vesic, A. S. (1977). *Design of Pile Foundations*. NCHRP Synthesis 42.
* Converse, F. J. & Labarre, E. (1947). "Group efficiency of piles."
* Das, B. M. (2014). *Principles of Foundation Engineering*, Ch. 9-10.
"""

from __future__ import annotations

import warnings

from typing import Sequence

import numpy as np

from geoeq.core.validation import check_positive, check_non_negative, check_range


# Meyerhof (1976) pile bearing capacity factor Nq*, for phi = 20..45 deg.
_NQ_STAR_PHI = np.arange(20, 46)
_NQ_STAR = np.array([
    12.4, 13.8, 15.5, 17.9, 21.4, 26.0, 29.5, 34.0, 39.7, 46.5, 56.7, 68.2,
    81.0, 96.0, 115.0, 143.0, 168.0, 194.0, 231.0, 276.0, 346.0, 420.0,
    525.0, 650.0, 780.0, 930.0])

# Vijayvergiya & Focht (1972): lambda against embedded length (m).
_LAMBDA_L = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70])
_LAMBDA = np.array([0.500, 0.336, 0.245, 0.200, 0.173, 0.150, 0.136, 0.132,
                    0.127, 0.118, 0.113, 0.110])

_PA = 100.0  # atmospheric pressure (kPa) used with Meyerhof's limit


# -----------------------------------------------------------------
# 1. End-bearing (point) resistance
# -----------------------------------------------------------------
def pile_end_bearing(
    phi: float = None, sigma_v_eff: float = None, c: float = None,
    method: str = "meyerhof", Su: float = None,
) -> dict:
    """Unit tip resistance q_p (kPa) at the pile base.

    Two regimes:

    * **Sand (drained):** q_p = sigma'_v * N_q*
        Meyerhof:  N_q* from his table for piles (56.7 at 30, 143 at 35
                   degrees), with q_p <= q_l = 0.5 * p_a * N_q* * tan(phi).
        Vesic:     a simplified N_q*, not Vesic's own formula (which needs
                   the rigidity index); far below it.
    * **Clay (undrained):** q_p = 9 * Su    (Skempton)

    Parameters
    ----------
    phi : float
        Friction angle (degrees). Required for sand. Meyerhof's table
        covers 20 to 45 degrees.
    sigma_v_eff : float
        Effective vertical stress at pile tip (kPa). Required for sand.
    Su : float
        Undrained shear strength at tip (kPa). Required for clay.
    method : str
        'meyerhof' | 'vesic' | 'skempton' (clay -- alias).
    c : float
        Optional drained cohesion (kPa). Adds c * Nc, for 'meyerhof' with
        the smaller factor of a shallow footing.

    Returns
    -------
    dict
        ``{'q_p': kPa, 'Nq_star': ..., 'method': ...}``, for 'meyerhof'
        also the limit ``'q_l'`` (kPa).

    Reference
    ---------
    Meyerhof (1976); Vesic (1977); Das (2014) Ch. 9.
    """
    method = method.lower()
    if Su is not None:
        # Clay -- Skempton's classical.
        check_positive(Su, "Su")
        return {"q_p": float(9 * Su), "Nc_star": 9.0, "method": "skempton_clay"}

    check_range(phi, "phi", 0, 50)
    check_positive(sigma_v_eff, "sigma_v_eff")
    phi_r = np.radians(phi)
    if method == "meyerhof":
        if not 20 <= phi <= 45:
            raise ValueError(
                "Meyerhof's Nq* table covers phi = 20 to 45 degrees.")
        Nq_star = np.interp(phi, _NQ_STAR_PHI, _NQ_STAR)
        q_l = 0.5 * _PA * Nq_star * np.tan(phi_r)
        q_p = min(sigma_v_eff * Nq_star, q_l)
        if c:
            Nq = np.exp(np.pi * np.tan(phi_r)) * \
                np.tan(np.pi / 4 + phi_r / 2) ** 2
            q_p += c * (Nq - 1) / np.tan(phi_r)
        return {"q_p": float(q_p), "Nq_star": float(Nq_star),
                "q_l": float(q_l), "method": method}
    if method == "vesic":
        # Reduced/refined per Vesic (1977).
        Nq_star = np.exp((np.pi / 2 + phi_r) * np.tan(phi_r)) * \
            np.tan(np.pi / 4 + phi_r / 2)
    else:
        raise ValueError("method must be 'meyerhof', 'vesic', or pass Su for clay.")
    q_p = sigma_v_eff * Nq_star
    if c:
        # Add cohesion contribution (Das Eq. 9.21).
        Nc_star = (Nq_star - 1) / np.tan(phi_r) if phi > 0 else 9.0
        q_p += c * Nc_star
    return {"q_p": float(q_p), "Nq_star": float(Nq_star), "method": method}


# -----------------------------------------------------------------
# 2. Skin friction (alpha / beta / lambda)
# -----------------------------------------------------------------
def pile_skin_friction(
    Su: float = None, sigma_v_eff: float = None,
    method: str = "alpha", phi: float = None,
    alpha: float = None, beta: float = None,
    K: float = None, delta: float = None, lambda_: float = None,
    layer_thicknesses: Sequence[float] = None, L: float = None,
) -> dict:
    """Unit shaft friction f_s along a pile.

    Methods (drained vs total stress):

    * **alpha (API RP 2A 1993)** -- total stress, for clays:
        f_s = alpha * Su, with psi = Su / sigma'_v and
        alpha = 0.5 psi^-0.5 (psi <= 1) or 0.5 psi^-0.25 (psi > 1), <= 1.
    * **beta (Burland 1973)** -- effective stress, for clays or sands:
        f_s = beta * sigma'_v   where beta = K * tan(delta).
        Default K = K0 = 1 - sin(phi); delta = phi.
    * **lambda (Vijayvergiya & Focht 1972)** -- offshore long piles:
        f_s,avg = lambda * (sigma'_v_avg + 2 * Su_avg)
        lambda falls with the embedded length: 0.245 at 10 m, 0.173 at
        20 m, 0.136 at 30 m, 0.110 from 70 m.

    Parameters
    ----------
    Su : float
        Undrained shear strength (kPa). Required for alpha and lambda.
        For lambda the mean over the whole embedded length.
    sigma_v_eff : float
        Effective vertical stress at depth (kPa). Required, except for alpha
        when ``alpha`` is given. For lambda the mean over the whole length.
    method : str
        'alpha' | 'beta' | 'lambda'.
    alpha, beta, K, delta, lambda_ : float
        Method-specific parameters. Computed when not given.
    layer_thicknesses : sequence, optional
        Only for ``lambda``: thickness (m) of each layer along the pile.
        ``Su`` and ``sigma_v_eff`` are then sequences with one mean value per
        layer, and ``L`` defaults to the sum.
    L : float, optional
        Embedded pile length (m). Required for ``lambda`` unless ``lambda_``
        or ``layer_thicknesses`` is given.

    Reference
    ---------
    API RP 2A (1993); Burland (1973); Vijayvergiya & Focht (1972).
    """
    method = method.lower()
    if method != "lambda" and layer_thicknesses is not None:
        raise ValueError("layer_thicknesses is only used by 'lambda'.")
    if method == "alpha":
        check_positive(Su, "Su")
        if alpha is None:
            if sigma_v_eff is None:
                raise ValueError(
                    "The API alpha depends on Su / sigma'_v: give "
                    "sigma_v_eff, or your own alpha.")
            check_positive(sigma_v_eff, "sigma_v_eff")
            psi = Su / sigma_v_eff
            alpha = min(1.0, 0.5 * psi ** (-0.5 if psi <= 1 else -0.25))
        return {"f_s": float(alpha * Su), "alpha": float(alpha),
                "method": "alpha"}
    if method == "beta":
        check_positive(sigma_v_eff, "sigma_v_eff")
        if beta is None:
            if K is None:
                if phi is None:
                    raise ValueError("beta method needs phi (or beta/K).")
                K = 1 - np.sin(np.radians(phi))
            if delta is None:
                if phi is None:
                    raise ValueError("beta method needs phi (or delta).")
                delta = phi
            beta = K * np.tan(np.radians(delta))
        return {"f_s": float(beta * sigma_v_eff), "beta": float(beta),
                "method": "beta"}
    if method == "lambda":
        if layer_thicknesses is not None:
            h = np.asarray(layer_thicknesses, dtype=float)
            su, sv = np.asarray(Su, float), np.asarray(sigma_v_eff, float)
            if su.shape != h.shape or sv.shape != h.shape or np.any(h <= 0):
                raise ValueError(
                    "Give one Su and one sigma_v_eff for each layer, and "
                    "positive thicknesses.")
            Su = float(np.sum(su * h) / h.sum())
            sigma_v_eff = float(np.sum(sv * h) / h.sum())
            if L is None:
                L = float(h.sum())
        check_positive(sigma_v_eff, "sigma_v_eff")
        check_positive(Su, "Su")
        if lambda_ is None:
            if L is None:
                raise ValueError(
                    "lambda depends on the embedded length: give L.")
            check_positive(L, "L")
            lambda_ = np.interp(L, _LAMBDA_L, _LAMBDA)
        f_s = lambda_ * (sigma_v_eff + 2 * Su)
        return {"f_s": float(f_s), "lambda": float(lambda_),
                "method": "lambda"}
    raise ValueError("method must be 'alpha', 'beta', or 'lambda'.")


# -----------------------------------------------------------------
# 3. Total axial capacity
# -----------------------------------------------------------------
def pile_capacity(
    D: float, L: float,
    q_p: float, f_s: float, area_base: float = None,
    perimeter: float = None, FS: float = 3.0,
) -> dict:
    """Axial capacity Q_ult = Q_p + Q_s = q_p * A_p + f_s * As.

    Parameters
    ----------
    D : float
        Pile diameter (m).
    L : float
        Pile length (embedded depth, m).
    q_p : float
        Unit tip resistance (kPa) -- from ``pile_end_bearing``.
    f_s : float
        Unit shaft friction (kPa) -- from ``pile_skin_friction``.
        Pass the depth-averaged value, or pre-multiply by length.
    area_base : float
        Base area (m^2). Default pi*D^2/4 (closed-ended round pile).
    perimeter : float
        Shaft perimeter (m). Default pi*D.
    FS : float
        Factor of safety on Q_ult.

    Reference
    ---------
    Das (2014) Eq. 9.20.
    """
    check_positive(D, "D")
    check_positive(L, "L")
    if area_base is None:
        area_base = np.pi * D ** 2 / 4.0
    if perimeter is None:
        perimeter = np.pi * D
    Q_p = q_p * area_base
    Q_s = f_s * perimeter * L
    Q_ult = Q_p + Q_s
    Q_all = Q_ult / FS
    return {
        "Q_p": float(Q_p), "Q_s": float(Q_s),
        "Q_ult": float(Q_ult), "Q_all": float(Q_all),
        "FS": float(FS),
    }


# -----------------------------------------------------------------
# 4. Group efficiency
# -----------------------------------------------------------------
def pile_group_efficiency(
    n: int, m: int, D: float, s: float, method: str = "converse_labarre",
) -> dict:
    """Group efficiency factor eta for an n x m pile group.

    Methods:
    * **Converse-Labarre**:
        eta = 1 - [theta * ((n-1)*m + (m-1)*n)] / (90 * n * m)
        with theta = atan(D/s) in degrees.
    * **Feld**: each pile loses 1/16 capacity for each adjacent pile.

    Reference
    ---------
    Converse & Labarre (1947); Feld (1943); Das (2014) Eq. 9.74.
    """
    if n < 1 or m < 1:
        raise ValueError("n, m must be >= 1.")
    check_positive(D, "D")
    check_positive(s, "s")
    method = method.lower()
    if method in ("converse_labarre", "cl"):
        theta = np.degrees(np.arctan(D / s))
        eta = 1 - theta * ((n - 1) * m + (m - 1) * n) / (90 * n * m)
    elif method == "feld":
        # Per pile: 1 - n_adj * 1/16. Average over the group.
        # Corner: 3 adj; edge: 5; interior: 8.
        total = 0.0
        for i in range(n):
            for j in range(m):
                adj = 0
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if (di, dj) == (0, 0):
                            continue
                        if 0 <= i + di < n and 0 <= j + dj < m:
                            adj += 1
                total += max(0, 1 - adj / 16)
        eta = total / (n * m)
    else:
        raise ValueError("method must be 'converse_labarre' or 'feld'.")
    return {"eta": float(eta), "method": method,
            "n_piles": n * m, "spacing_ratio": s / D}


# -----------------------------------------------------------------
# 5. Pile-head settlement (Vesic semi-empirical)
# -----------------------------------------------------------------
def pile_settlement(
    Q_w: float, Q_p: float, Q_s: float, D: float, L: float, Es: float,
    Ep: float = 25e6, mu_s: float = 0.3,
    Cp: float = None, Cs: float = None, qp_ult: float = None,
) -> dict:
    """Vesic's three-component settlement of a single pile.

        s  = s1 + s2 + s3
        s1 = (Q_p + 0.5 Q_s) L / (A_p E_p)    -- pile compression
        s2 = Q_p C_p / (D q_p)                -- tip load
        s3 = Q_s C_s / (L q_p)                -- shaft load

    where q_p is the *ultimate* unit tip resistance.

    Parameters
    ----------
    Q_w : float
        Working axial load (kN).
    Q_p : float
        Tip load at working condition (kN).
    Q_s : float
        Shaft load at working condition (kN).
    D, L : float
        Pile diameter and length (m).
    Es : float
        Soil elastic modulus (kPa). Not used by these equations; kept so
        existing calls still work.
    Ep : float
        Pile material modulus (kPa). Default 25 GPa (concrete).
    mu_s : float
        Soil Poisson's ratio. Not used, see ``Es``.
    Cp : float
        Empirical tip-settlement coefficient (Das Table 9.5). Without it
        0.03 is used, with a warning: that is for driven piles. For bored
        piles it is several times higher.
    Cs : float, optional
        Shaft-settlement coefficient. Default (0.93 + 0.16 sqrt(L/D)) * Cp.
    qp_ult : float
        Ultimate unit tip resistance (kPa), e.g. from
        ``pile_end_bearing``. Required.

    Reference
    ---------
    Vesic (1977); Das (2014) Eq. 9.83-9.86; USACE EM 1110-2-2906.
    """
    check_positive(D, "D")
    check_positive(L, "L")
    check_positive(Es, "Es")
    check_positive(Ep, "Ep")
    if qp_ult is None:
        raise ValueError(
            "qp_ult (ultimate unit tip resistance, kPa) is required.")
    check_positive(qp_ult, "qp_ult")
    if Cp is None:
        Cp = 0.03
        warnings.warn(
            "Cp is not given; 0.03 is used, which is for driven piles. A "
            "bored pile settles several times more at the tip: give its Cp.",
            UserWarning, stacklevel=2)
    check_positive(Cp, "Cp")
    # s1: elastic compression of pile shaft.
    # s1 = (Q_p + xi * Q_s) * L / (A_p * E_p)   with xi ~ 0.5 to 0.67 (avg).
    xi = 0.5
    A_p = np.pi * D ** 2 / 4
    s1 = (Q_p + xi * Q_s) * L / (A_p * Ep)
    # s2: tip settlement caused by Q_p.
    s2 = Q_p * Cp / (D * qp_ult)
    if Cs is None:
        Cs = (0.93 + 0.16 * np.sqrt(L / D)) * Cp
    # s3: shaft skin friction transferred load.
    s3 = Q_s * Cs / (L * qp_ult)
    s_total = s1 + s2 + s3
    return {
        "s1_elastic": float(s1), "s2_tip": float(s2), "s3_shaft": float(s3),
        "s_total": float(s_total),
    }
