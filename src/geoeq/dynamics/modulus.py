"""
Shear modulus and damping for soil dynamics.

Small-strain shear modulus Gmax:
    Gmax = rho * Vs^2                (direct from shear-wave velocity)
    Gmax_hardin = A * F(e) * OCR^k * sqrt(sigma'_m)    (Hardin & Black 1968)

Modulus reduction (G/Gmax) and damping (D) curves use Darendeli (2001)
empirical functions controlled by PI, OCR, and confining stress.

References
----------
* Hardin & Black (1968); Hardin & Drnevich (1972).
* Darendeli, M. B. (2001). PhD thesis, UT Austin.
* Seed & Idriss (1970, 1986) reduction curves for sand/gravel.
"""

from __future__ import annotations

import numpy as np

from geoeq.core.validation import check_positive, check_non_negative


# -----------------------------------------------------------------
# Small-strain shear modulus
# -----------------------------------------------------------------
def gmax(Vs: float, gamma: float = 18.0) -> float:
    """Small-strain shear modulus Gmax from shear-wave velocity Vs.

        Gmax = rho * Vs^2    (kPa)

    Parameters
    ----------
    Vs : float
        Shear-wave velocity (m/s).
    gamma : float
        Total unit weight (kN/m^3). Default 18.

    Returns
    -------
    Gmax : float
        Small-strain shear modulus (kPa).

    Reference
    ---------
    Stokoe et al. (1999); Das (2010) Eq. 11.18.
    """
    check_positive(Vs, "Vs")
    check_positive(gamma, "gamma")
    rho = gamma * 1000 / 9.81  # kN/m^3 -> kg/m^3
    return float(rho * Vs ** 2 / 1000)  # Pa -> kPa


def gmax_hardin(e: float, sigma_m_eff: float, OCR: float = 1.0,
                PI: float = 0, soil_type: str = "round_grained") -> float:
    """Gmax from Hardin & Black (1968) / Hardin & Drnevich (1972).

        Gmax = A * F(e) * OCR^k * sqrt(sigma'_m)   (Gmax, sigma'_m in kPa)

    * Round-grained sands:    A = 6900,  F(e) = (2.17 - e)^2 / (1 + e)
    * Angular-grained sands:  A = 3230,  F(e) = (2.97 - e)^2 / (1 + e)
    * Clays:                  A = 3230,  F(e) = (2.97 - e)^2 / (1 + e)

    ``A`` is dimensional: it holds only for stresses in kPa.

    Parameters
    ----------
    e : float
        Void ratio (-).
    sigma_m_eff : float
        Mean effective confining stress (kPa).
    OCR : float
        Over-consolidation ratio.
    PI : float
        Plasticity index. Sets k via Hardin-Drnevich table:
            PI=0:   k=0
            PI=20:  k=0.18
            PI=40:  k=0.30
            PI=60:  k=0.41
            PI=80:  k=0.48
            PI>=100: k=0.50
    soil_type : str
        'round_grained' | 'angular_grained' | 'clay'.

    Returns
    -------
    Gmax : float
        Small-strain shear modulus (kPa).

    Reference
    ---------
    Hardin & Black (1968); Hardin & Drnevich (1972); Kramer (1996) Eq. 6.9.
    """
    check_positive(e, "e")
    check_positive(sigma_m_eff, "sigma_m_eff")
    check_positive(OCR, "OCR")
    soil_type = soil_type.lower()
    if soil_type == "round_grained":
        A, F = 6900, (2.17 - e) ** 2 / (1 + e)
    elif soil_type in ("angular_grained", "angular"):
        A, F = 3230, (2.97 - e) ** 2 / (1 + e)
    elif soil_type == "clay":
        A, F = 3230, (2.97 - e) ** 2 / (1 + e)
    else:
        raise ValueError(
            "soil_type must be 'round_grained', 'angular_grained', or 'clay'.")
    # k from PI (Kramer 1996 Table 6.4)
    k_table = [(0, 0), (20, 0.18), (40, 0.30),
               (60, 0.41), (80, 0.48), (100, 0.50)]
    PI_clip = min(max(PI, 0), 100)
    # piecewise linear
    for (pi1, k1), (pi2, k2) in zip(k_table[:-1], k_table[1:]):
        if pi1 <= PI_clip <= pi2:
            k = k1 + (k2 - k1) * (PI_clip - pi1) / (pi2 - pi1)
            break
    else:
        k = 0.5
    return float(A * F * OCR ** k * np.sqrt(sigma_m_eff))


# -----------------------------------------------------------------
# Darendeli (2001) modulus-reduction and damping curves
# -----------------------------------------------------------------
def _darendeli_gamma_r(sigma_m_eff: float, PI: float, OCR: float,
                        freq_Hz: float = 1.0, N_cycles: float = 10) -> float:
    """Reference shear strain gamma_r in % (Darendeli 2001 Eq. 8.12)."""
    pa = 101.325
    sigma_norm = sigma_m_eff / pa
    # Darendeli's fitted constants:
    phi1, phi2, phi3, phi4 = 0.0352, 0.0010, 0.3246, 0.3483
    gamma_r = (phi1 + phi2 * PI * OCR ** phi3) * sigma_norm ** phi4
    return float(gamma_r)


_DARENDELI_A = 0.9190  # curvature of the G/Gmax curve


# Vucetic & Dobry (1991) chart: strain (decimal), then G/Gmax and damping
# for each plasticity index.
_VD_STRAIN = np.array([1e-6, 3.16e-6, 1e-5, 3.16e-5, 1e-4, 3.16e-4, 1e-3,
                       3.16e-3, 1e-2])
_VD_PI = np.array([0, 15, 30, 50, 100, 200])
_VD_G = np.array([
    [1.0, 1.0, 0.96, 0.88, 0.70, 0.47, 0.26, 0.11, 0.03],
    [1.0, 1.0, 0.99, 0.94, 0.81, 0.64, 0.41, 0.22, 0.10],
    [1.0, 1.0, 1.00, 0.98, 0.90, 0.75, 0.53, 0.35, 0.17],
    [1.0, 1.0, 1.00, 1.00, 0.95, 0.84, 0.67, 0.47, 0.25],
    [1.0, 1.0, 1.00, 1.00, 0.98, 0.92, 0.81, 0.63, 0.37],
    [1.0, 1.0, 1.00, 1.00, 1.00, 0.96, 0.89, 0.75, 0.53]])
_VD_D = np.array([
    [0.01, 0.01, 0.01, 0.030, 0.054, 0.098, 0.150, 0.203, 0.240],
    [0.01, 0.01, 0.01, 0.026, 0.045, 0.075, 0.116, 0.160, 0.200],
    [0.01, 0.01, 0.01, 0.021, 0.038, 0.059, 0.088, 0.125, 0.169],
    [0.01, 0.01, 0.01, 0.018, 0.029, 0.043, 0.062, 0.095, 0.135],
    [0.01, 0.01, 0.01, 0.015, 0.020, 0.029, 0.041, 0.065, 0.098],
    [0.01, 0.01, 0.01, 0.013, 0.016, 0.021, 0.030, 0.048, 0.081]])


def _vucetic_dobry(table: np.ndarray, strain: float, PI: float) -> float:
    """Read the chart, linear in PI and in the logarithm of the strain."""
    if not 0 <= PI <= 200:
        raise ValueError("The Vucetic-Dobry chart covers PI = 0 to 200.")
    if strain > _VD_STRAIN[-1] * (1 + 1e-9):
        raise ValueError("The Vucetic-Dobry chart ends at 1 % strain.")
    x = np.log10(max(strain, _VD_STRAIN[0]))
    by_PI = [np.interp(x, np.log10(_VD_STRAIN), row) for row in table]
    return float(np.interp(PI, _VD_PI, by_PI))


def modulus_reduction(
    strain: float, sigma_m_eff: float = 100.0, PI: float = 15,
    OCR: float = 1.0, method: str = "darendeli",
) -> float:
    """Modulus-reduction ratio G/Gmax at shear strain ``strain`` (%).

        G / Gmax = 1 / (1 + (gamma / gamma_r)^a)

    where gamma_r is the reference strain (Darendeli 2001) and a = 0.919.

    Parameters
    ----------
    strain : float
        Shear strain (decimal, e.g. 0.001 = 0.1%).
    sigma_m_eff : float
        Mean effective confining stress (kPa). Default 100.
    PI : float
        Plasticity index. Default 15.
    OCR : float
        Over-consolidation ratio. Default 1.
    method : str
        'darendeli' (2001) or 'vucetic_dobry' (1991 chart, digitised; up to
        1 % strain). The chart depends on strain and PI only.

    Returns
    -------
    G_over_Gmax : float
        Modulus reduction ratio (-).

    Reference
    ---------
    Darendeli (2001) Eq. 8.10-8.12; Vucetic & Dobry (1991).
    """
    check_non_negative(strain, "strain")
    method = method.lower()
    gamma_pct = strain * 100  # decimal -> %
    if method == "darendeli":
        gamma_r = _darendeli_gamma_r(sigma_m_eff, PI, OCR)
        a = _DARENDELI_A
        return float(1.0 / (1.0 + (gamma_pct / gamma_r) ** a))
    if method in ("vucetic_dobry", "vd"):
        return _vucetic_dobry(_VD_G, strain, PI)
    raise ValueError("method must be 'darendeli' or 'vucetic_dobry'.")


def damping_ratio(
    strain: float, sigma_m_eff: float = 100.0, PI: float = 15,
    OCR: float = 1.0, freq_Hz: float = 1.0, N_cycles: float = 10,
    method: str = "darendeli",
) -> float:
    """Equivalent-linear damping ratio D (decimal, e.g. 0.05 = 5%).

    Darendeli (2001), all damping values in %:

        D       = b * (G/Gmax)^0.1 * D_masing + D_min
        b       = 0.6329 - 0.0057 * ln(N_cycles)
        D_min   = (0.8005 + 0.0129 * PI * OCR^-0.1069)
                  * (sigma'_m/pa)^-0.2889 * (1 + 0.2919 * ln(freq_Hz))
        D_masing = c1 * D1 + c2 * D1^2 + c3 * D1^3

    D1 is the Masing damping of a hyperbola with a = 1, and c1 to c3
    correct it for a = 0.919.

    Parameters
    ----------
    strain : float
        Shear strain (decimal, e.g. 0.001 = 0.1%).
    sigma_m_eff : float
        Mean effective confining stress (kPa). Default 100.
    PI : float
        Plasticity index. Default 15.
    OCR : float
        Over-consolidation ratio. Default 1.
    freq_Hz : float
        Loading frequency (Hz). Default 1.
    N_cycles : float
        Number of loading cycles, 1 or more. Default 10.
    method : str
        'darendeli' (2001) or 'vucetic_dobry' (1991 chart, digitised; up to
        1 % strain). The chart depends on strain and PI only.

    Returns
    -------
    float
        Damping ratio (decimal).

    Reference
    ---------
    Darendeli (2001), Ch. 8 and 10; Vucetic & Dobry (1991).
    """
    check_non_negative(strain, "strain")
    method = method.lower()
    if method in ("vucetic_dobry", "vd"):
        return _vucetic_dobry(_VD_D, strain, PI)
    if method != "darendeli":
        raise ValueError("method must be 'darendeli' or 'vucetic_dobry'.")

    check_positive(sigma_m_eff, "sigma_m_eff")
    check_positive(freq_Hz, "freq_Hz")
    if N_cycles < 1:
        raise ValueError("N_cycles must be 1 or more.")
    rate = 1 + 0.2919 * np.log(freq_Hz)
    if rate <= 0:
        raise ValueError("The rate term is not valid below about 0.033 Hz.")

    D_min = ((0.8005 + 0.0129 * PI * OCR ** -0.1069)
             * (sigma_m_eff / 101.325) ** -0.2889 * rate)
    if strain == 0:
        return float(D_min / 100.0)

    x = strain * 100 / _darendeli_gamma_r(sigma_m_eff, PI, OCR)
    if x < 1e-3:
        # Series of the expression below, which loses its digits here.
        D1 = 100 / np.pi * (2 * x / 3 - x ** 2 / 3)
    else:
        D1 = 100 / np.pi * (4 * (x - np.log1p(x)) * (1 + x) / x ** 2 - 2)
    a = _DARENDELI_A
    c1 = -1.1143 * a ** 2 + 1.8618 * a + 0.2523
    c2 = 0.0805 * a ** 2 - 0.0710 * a - 0.0095
    c3 = -0.0005 * a ** 2 + 0.0002 * a + 0.0003
    D_masing = c1 * D1 + c2 * D1 ** 2 + c3 * D1 ** 3

    b = 0.6329 - 0.0057 * np.log(N_cycles)
    G_Gmax = modulus_reduction(strain, sigma_m_eff, PI, OCR)
    return float((b * G_Gmax ** 0.1 * D_masing + D_min) / 100.0)
