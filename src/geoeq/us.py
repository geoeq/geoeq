"""
GeoEq in US customary units.

    from geoeq import us

    us.bearing_capacity(c=200, gamma=115, Df=3, B=5, phi=30)["q_u"]   # psf
    us.units("bearing_capacity")                 # the unit of every argument

The names and the arguments are those of ``geoeq``. Each function converts
your input to SI, calls the function of the same name in ``geoeq``, and
converts the result back, so both give the same answer.

Units
-----
================================  =====================================
Length, depth, footing size       ft
Stress, strength, soil modulus    psf (lb/ft2)
Unit weight                       pcf (lb/ft3)
Force, moment                     lb, lb.ft (walls: per ft of wall)
Pile loads                        kip
Settlement, small movements       in
Modulus of a pile                 ksi
Hydraulic conductivity, flow      ft/day, ft3/day
Shear-wave velocity               ft/s
================================  =====================================

``units(name)`` lists the units of one function; ``help(us.name)`` shows
them too. ``convert(value, from_unit, to_unit)`` handles the rest, such as
tsf, ksf, psi, tons or gpm.

Laboratory tests that ASTM reports in metric units stay metric: sieve and
hydrometer (mm, g), specific gravity (g, cm3) and laboratory permeability
(cm, cm/s). Most plots have SI axes and are not offered here; asking for one
raises AttributeError.

Water weighs 9.81 kN/m3 in all of GeoEq, which is 62.45 pcf. Hand
calculations with 62.4 pcf differ by less than 0.1 %.
"""

from __future__ import annotations

import functools
import inspect
import re
from dataclasses import dataclass
from typing import Any, ClassVar, Dict

import numpy as np

import geoeq as _si
from geoeq.core.constants import GAMMA_WATER
from geoeq.profile.profile import SoilProfile as _SoilProfile
from geoeq.profile.soil import Soil as _Soil

# ---------------------------------------------------------------------
# Units: name -> (quantity, size in m, kN, kPa, s, kg)
# ---------------------------------------------------------------------
_FT = 0.3048                    # m, exact
_IN = 0.0254                    # m, exact
_LB = 4.4482216152605e-3        # kN, exact
_PSF = _LB / _FT ** 2           # kPa
_LBM = 0.45359237               # kg, exact
_DAY = 86400.0                  # s
_GAL = 231 * _IN ** 3           # m3, exact

_UNITS: Dict[str, tuple] = {
    "m": ("length", 1.0), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "ft": ("length", _FT), "in": ("length", _IN),
    "m2": ("area", 1.0), "cm2": ("area", 1e-4), "mm2": ("area", 1e-6),
    "ft2": ("area", _FT ** 2), "in2": ("area", _IN ** 2),
    "m3": ("volume", 1.0), "cm3": ("volume", 1e-6),
    "ft3": ("volume", _FT ** 3), "in3": ("volume", _IN ** 3),
    "gal": ("volume", _GAL),
    "kN": ("force", 1.0), "MN": ("force", 1000.0), "lb": ("force", _LB),
    "kip": ("force", 1000 * _LB), "ton": ("force", 2000 * _LB),
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "lbm": ("mass", _LBM),
    "kPa": ("stress", 1.0), "MPa": ("stress", 1e3), "GPa": ("stress", 1e6),
    "psf": ("stress", _PSF), "ksf": ("stress", 1000 * _PSF),
    "tsf": ("stress", 2000 * _PSF),
    "psi": ("stress", _LB / _IN ** 2), "ksi": ("stress", 1e3 * _LB / _IN ** 2),
    "kN/m3": ("unit weight", 1.0), "pcf": ("unit weight", _LB / _FT ** 3),
    "pci": ("unit weight", _LB / _IN ** 3),
    "kN/m": ("force per length", 1.0), "lb/ft": ("force per length", _LB / _FT),
    "kip/ft": ("force per length", 1e3 * _LB / _FT),
    "kN.m": ("moment", 1.0), "lb.ft": ("moment", _LB * _FT),
    "kip.ft": ("moment", 1e3 * _LB * _FT),
    "kN.m/m": ("moment per length", 1.0), "lb.ft/ft": ("moment per length", _LB),
    "m/s": ("velocity", 1.0), "cm/s": ("velocity", 0.01),
    "m/day": ("velocity", 1 / _DAY), "ft/s": ("velocity", _FT),
    "ft/min": ("velocity", _FT / 60), "ft/day": ("velocity", _FT / _DAY),
    "m3/s": ("flow", 1.0), "ft3/s": ("flow", _FT ** 3),
    "ft3/day": ("flow", _FT ** 3 / _DAY), "gpm": ("flow", _GAL / 60),
    "m2/s": ("diffusivity", 1.0), "cm2/min": ("diffusivity", 1e-4 / 60),
    "ft2/day": ("diffusivity", _FT ** 2 / _DAY),
    "in2/min": ("diffusivity", _IN ** 2 / 60),
    "kN.s/m": ("impedance", 1.0), "kip.s/ft": ("impedance", 1e3 * _LB / _FT),
    # Fitted constants of the pile load tests.
    "1/kN": ("per force", 1.0), "1/kip": ("per force", 1e-3 / _LB),
    "mm/kN": ("flexibility", 1e-3), "in/kip": ("flexibility", _IN / (1e3 * _LB)),
    "1/(mm^0.5.kN)": ("Hansen slope", 1e-3 ** -0.5),
    "1/(in^0.5.kip)": ("Hansen slope", _IN ** -0.5 / (1e3 * _LB)),
    "mm^0.5/kN": ("Hansen intercept", 1e-3 ** 0.5),
    "in^0.5/kip": ("Hansen intercept", _IN ** 0.5 / (1e3 * _LB)),
}


def _factor(from_unit: str, to_unit: str) -> float:
    for unit in (from_unit, to_unit):
        if unit not in _UNITS:
            raise ValueError(
                f"Unknown unit {unit!r}. Known units: {', '.join(_UNITS)}.")
    (q_from, f_from), (q_to, f_to) = _UNITS[from_unit], _UNITS[to_unit]
    if q_from != q_to:
        raise ValueError(
            f"Cannot convert {from_unit} ({q_from}) to {to_unit} ({q_to}).")
    return f_from / f_to


def _scale(value: Any, factor: float) -> Any:
    """Multiply a number, array or (nested) list; leave the rest alone."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_scale(v, factor) for v in value)
    if isinstance(value, (int, float)):
        return value * factor
    return np.asarray(value) * factor if np.ndim(value) else value * factor


def convert(value: Any, from_unit: str, to_unit: str) -> Any:
    """Convert a number, list or array from one unit to another.

    ``lb``, ``kip`` and ``ton`` (2000 lb) are forces; the mass is ``lbm``.

    Examples
    --------
    >>> from geoeq import us
    >>> round(us.convert(1.5, "tsf", "psf"))
    3000
    >>> round(us.convert(100, "kPa", "psf"), 1)
    2088.5
    """
    return _scale(value, _factor(from_unit, to_unit))


# ---------------------------------------------------------------------
# Units of each function: argument or result -> (US unit, SI unit)
# ---------------------------------------------------------------------
_ft = ("ft", "m")
_ft2 = ("ft2", "m2")
_in = ("in", "m")               # results the SI function gives in metres
_in_mm = ("in", "mm")
_in_cm = ("in", "cm")
_psf = ("psf", "kPa")
_pcf = ("pcf", "kN/m3")
_lb = ("lb", "kN")
_lb_ft = ("lb/ft", "kN/m")
_kip = ("kip", "kN")
_k = ("ft/day", "m/s")
_Q = ("ft3/day", "m3/s")
_ksi = ("ksi", "kPa")
_fps = ("ft/s", "m/s")

_LOAD_TEST = {"load": _kip, "settlement": _in_mm}
_CBR_IN = {"penetration": _in_mm, "load": _lb}
_CBR_OUT = {"load_2_54": _lb, "load_5_08": _lb, "zero_offset": _in_mm}

# name -> (arguments, results). Results are a dict of the keys that have a
# unit, or one pair if the function returns a number or an array.
_WRAPPED: Dict[str, tuple] = {
    # Soil properties
    "sensitivity": ({"Su_undisturbed": _psf, "Su_remolded": _psf}, {}),
    # Laboratory
    "direct_shear": ({"normal_stress": _psf, "shear_stress": _psf},
                     {"c": _psf}),
    "triaxial": ({"sigma3": _psf, "delta_sigma": _psf},
                 {"c": _psf, "Su": _psf, "sigma1": _psf, "sigma3": _psf}),
    "unconfined": ({"qu": _psf}, {"qu": _psf, "Su": _psf}),
    "oedometer": ({"stress": _psf}, {"stress": _psf}),
    "preconsolidation": ({"stress": _psf}, {"pc": _psf}),
    "cv": ({"deformation": _in_mm, "H_dr": _in_cm},
           {"cv": ("ft2/day", "cm2/min"), "d0": _in_mm, "d100": _in_mm,
            "d90": _in_mm}),
    "proctor": ({"dry_density": _pcf}, {"gamma_d_max": _pcf, "coeffs": _pcf}),
    "zav_line": ({"gamma_w": _pcf}, {"dry_density": _pcf}),
    "saturation_line": ({"gamma_w": _pcf}, {"dry_density": _pcf}),
    "relative_compaction": ({"gamma_d": _pcf, "gamma_d_max": _pcf}, {}),
    "cbr_test": ({**_CBR_IN, "area": ("in2", "cm2")}, _CBR_OUT),
    # Site investigation
    "spt_n160": ({"sigma_v": _psf, "pa": _psf}, {}),
    "spt_friction_angle": ({"sigma_v": _psf, "pa": _psf}, {}),
    "spt_su": ({}, _psf),
    "spt_modulus": ({}, _psf),
    "cpt_normalize": ({k: _psf for k in (
        "qt", "fs", "sigma_v", "sigma_v_eff", "u2", "u0")}, {}),
    "cpt_friction_angle": ({"qt": _psf, "sigma_v_eff": _psf}, {}),
    "cpt_su": ({"qt": _psf, "sigma_v": _psf}, _psf),
    "cpt_dr": ({"qc": _psf, "sigma_v_eff": _psf}, {}),
    "cpt_modulus": ({"qt": _psf, "sigma_v": _psf, "sigma_v_eff": _psf}, _psf),
    "vane_su": ({"T": ("lb.ft", "kN.m"), "D": _in, "H": _in}, _psf),
    "vane_correction": ({"Su_fvt": _psf}, _psf),
    "vane_remolded": ({"T_peak": ("lb.ft", "kN.m"),
                       "T_remolded": ("lb.ft", "kN.m"), "D": _in, "H": _in},
                      {"Su_peak": _psf, "Su_remolded": _psf}),
    "pmt_parameters": ({"pressure": _psf, "elastic_range": _psf},
                       {k: _psf for k in ("Em", "pL", "p0", "pf")}),
    "pmt_modulus": ({"Em": _psf}, _psf),
    "pmt_su": ({"pL": _psf, "p0": _psf, "sigma_h0": _psf}, _psf),
    "pmt_bearing": ({"pL": _psf, "p0": _psf, "sigma_v": _psf, "De": _ft,
                     "B": _ft, "L": _ft},
                    {"qu": _psf, "net_limit_pressure": _psf}),
    "pmt_settlement": ({"q": _psf, "B": _ft, "Em": _psf, "B0": _ft,
                        "De": _ft}, _in),
    "pmt_ko": ({"p0": _psf, "sigma_v": _psf, "u0": _psf}, {}),
    "plt_bearing": ({"pressure": _psf, "settlement": _in_mm},
                    {"qu": _psf, "settlement_at_failure": _in_mm}),
    "plt_subgrade_modulus": ({"pressure": _psf, "settlement": _in_mm,
                              "plate_size": _ft},
                             {"ks": ("pci", "kN/m3"),
                              "mean_ks": ("pci", "kN/m3")}),
    "plt_settlement_correction": ({"s_plate": _in_mm, "B_plate": _ft,
                                   "B_foundation": _ft}, _in_mm),
    "plt_elastic_modulus": ({"pressure": _psf, "settlement": _in_mm,
                             "plate_diameter": _ft}, _psf),
    "field_cbr_test": ({**_CBR_IN, "area": ("in2", "mm2")}, _CBR_OUT),
    "dcp_cbr": ({"dcpi": _in_mm}, {}),
    "slug_test": ({"r": _ft, "R": _ft, "Le": _ft}, _k),
    "pumping_test_confined": (
        {"Q": _Q, "h1": _ft, "h2": _ft, "r1": _ft, "r2": _ft, "H": _ft},
        {"k": _k, "T": ("ft2/day", "m2/s")}),
    "pumping_test_unconfined": (
        {"Q": _Q, "h1": _ft, "h2": _ft, "r1": _ft, "r2": _ft}, {"k": _k}),
    "lefranc_test": ({"Q": _Q, "H": _ft, "D": _ft, "L": _ft}, _k),
    # Pile load tests and driving
    "davisson": ({**_LOAD_TEST, "diameter": _in_mm, "length": ("ft", "mm"),
                  "area": ("in2", "mm2"), "elastic_modulus": ("ksi", "GPa")},
                 {"Qu_davisson": _kip, "settlement_at_failure": _in_mm,
                  "elastic_compression_offset": _in_mm}),
    "chin": (_LOAD_TEST, {"Qu_chin": _kip, "slope": ("1/kip", "1/kN"),
                          "intercept": ("in/kip", "mm/kN")}),
    "de_beer": (_LOAD_TEST, {"Qu_de_beer": _kip,
                             "settlement_at_failure": _in_mm}),
    "hansen_80": (_LOAD_TEST, {
        "Qu_hansen": _kip, "settlement_at_failure": _in_mm,
        "a": ("1/(in^0.5.kip)", "1/(mm^0.5.kN)"),
        "b": ("in^0.5/kip", "mm^0.5/kN")}),
    "fhwa_5_percent": ({**_LOAD_TEST, "diameter": _in_mm},
                       {"Qu_fhwa": _kip, "settlement_criterion": _in_mm}),
    "case_method": ({"F1": _kip, "F2": _kip, "v1": _fps, "v2": _fps,
                     "impedance": ("kip.s/ft", "kN.s/m")},
                    {"R_total": _kip, "R_static": _kip}),
    "hiley": ({"hammer_weight": _kip, "drop_height": _ft, "set_per_blow": _in,
               "elastic_compression": _in, "pile_weight": _kip},
              {"Qu_hiley": _kip, "energy_input": ("kip.ft", "kN.m")}),
    "danish_formula": ({"hammer_weight": _kip, "drop_height": _ft,
                        "set_per_blow": _in, "pile_length": _ft,
                        "pile_area": ("in2", "m2"), "pile_modulus": _ksi},
                       {"Qu_danish": _kip, "elastic_compression_term": _in}),
    "enr": ({"hammer_weight": _kip, "drop_height": _ft, "set_per_blow": _in,
             "rebound": _in}, {"Qa_enr": _kip, "Qu_enr": _kip}),
    "pile_impedance": ({"elastic_modulus": _ksi, "area": ("in2", "m2"),
                        "wave_speed": _fps},
                       {"impedance": ("kip.s/ft", "kN.s/m")}),
    "beta_integrity": ({"force_down": _kip, "force_up": _kip,
                        "shaft_resistance": _kip}, {}),
    "pile_length_ratio": ({"measured_length": _ft, "known_length": _ft}, {}),
    # Stresses in the ground
    "total_stress": ({"gamma": _pcf, "depth": _ft}, _psf),
    "pore_pressure": ({"z": _ft, "z_w": _ft, "gamma_w": _pcf}, _psf),
    "effective_stress": ({"sigma": _psf, "u": _psf}, _psf),
    "capillary_rise": ({}, _ft),
    "boussinesq_point": ({"P": _lb, "z": _ft, "r": _ft}, _psf),
    "boussinesq_line": ({"q": _lb_ft, "z": _ft, "x": _ft}, _psf),
    "boussinesq_strip": ({"q": _psf, "B": _ft, "z": _ft, "x": _ft}, _psf),
    "boussinesq_circular": ({"q": _psf, "R": _ft, "z": _ft}, _psf),
    "boussinesq_rect": ({"q": _psf, "B": _ft, "L": _ft, "z": _ft}, _psf),
    "westergaard_point": ({"P": _lb, "z": _ft, "r": _ft}, _psf),
    "stress_2to1": ({"q": _psf, "B": _ft, "L": _ft, "z": _ft}, _psf),
    "stress_bulb": ({"P": _lb, "z_range": _ft, "r_range": _ft},
                    {"z": _ft, "r": _ft, "sigma": _psf}),
    # Seepage
    "darcy_flow": ({"k": _k, "A": _ft2}, _Q),
    "hydraulic_gradient": ({"dh": _ft, "L": _ft}, {}),
    "equivalent_k": ({"k_layers": _k, "H_layers": _ft}, _k),
    "flow_net": ({"k": _k, "dh": _ft, "L": _ft}, _Q),
    # Bearing capacity
    "bearing_capacity": ({"c": _psf, "gamma": _pcf, "Df": _ft, "B": _ft,
                          "L": _ft, "gamma_above": _pcf}, {"q_u": _psf}),
    "bearing_allowable": ({"q_u": _psf}, _psf),
    "bearing_shape_factors": ({"B": _ft, "L": _ft}, {}),
    "bearing_depth_factors": ({"Df": _ft, "B": _ft}, {}),
    "bearing_inclination_factors": ({"c": _psf}, {}),
    # Settlement
    "settlement_immediate": ({"q": _psf, "B": _ft, "Es": _psf, "L": _ft}, _in),
    "settlement_primary": ({"H": _ft, "sigma0": _psf, "delta_sigma": _psf,
                            "sigma_pc": _psf}, _in),
    "settlement_secondary": ({"H": _ft}, _in),
    "settlement_schmertmann": (
        {"q_net": _psf, "B": _ft, "Es": _psf, "layers": _ft, "Df": _ft,
         "sigma_v_at_base": _psf, "gamma": _pcf},
        {"S": _in, "z_peak": _ft, "z_max": _ft}),
    "consolidation_time": ({"Hdr": _ft, "cv": ("ft2/day", "m2/s")}, None),
    # Earth pressure and walls, per ft of wall
    "earth_pressure": ({"gamma": _pcf, "H": _ft, "c": _psf, "surcharge": _psf,
                        "water_table": _ft},
                       {"P_total": _lb_ft, "P_water": _lb_ft, "P_soil": _lb_ft,
                        "h_point": _ft, "sigma_top": _psf, "sigma_bot": _psf}),
    "tension_crack_depth": ({"c": _psf, "gamma": _pcf}, _ft),
    "wall_overturning": (
        {"resisting_moments": ("lb.ft/ft", "kN.m/m"),
         "driving_moments": ("lb.ft/ft", "kN.m/m")},
        {"M_resisting": ("lb.ft/ft", "kN.m/m"),
         "M_driving": ("lb.ft/ft", "kN.m/m")}),
    "wall_sliding": (
        {"horizontal_forces": _lb_ft, "vertical_forces": _lb_ft,
         "c_base": _psf, "B": _ft, "Pp": _lb_ft},
        {k: _lb_ft for k in ("sum_V", "sum_H", "R_friction", "R_cohesion",
                             "Pp", "R_total")}),
    "wall_bearing": ({"V": _lb_ft, "M_net": ("lb.ft/ft", "kN.m/m"), "B": _ft,
                      "q_ult": _psf},
                     {"e": _ft, "q_max": _psf, "q_min": _psf, "q_ult": _psf}),
    "sheet_pile": ({"gamma": _pcf, "H": _ft, "c": _psf, "gamma_sub": _pcf,
                    "water_table": _ft}, {"D_theory": _ft, "D_design": _ft}),
    # Piles
    "pile_end_bearing": ({"sigma_v_eff": _psf, "c": _psf, "Su": _psf},
                         {"q_p": _psf, "q_l": _psf}),
    "pile_skin_friction": ({"Su": _psf, "sigma_v_eff": _psf,
                            "layer_thicknesses": _ft, "L": _ft},
                           {"f_s": _psf}),
    "pile_capacity": ({"D": _ft, "L": _ft, "q_p": _psf, "f_s": _psf,
                       "area_base": _ft2, "perimeter": _ft},
                      {k: _kip for k in ("Q_p", "Q_s", "Q_ult", "Q_all")}),
    "pile_settlement": ({"Q_w": _kip, "Q_p": _kip, "Q_s": _kip, "D": _ft,
                         "L": _ft, "Es": _psf, "Ep": _ksi, "qp_ult": _psf},
                        {k: _in for k in ("s1_elastic", "s2_tip", "s3_shaft",
                                          "s_total")}),
    "pile_group_efficiency": ({"D": _ft, "s": _ft}, {}),
    # Slopes
    "infinite_slope": ({"c": _psf, "gamma": _pcf, "H": _ft,
                        "gamma_sat": _pcf}, {}),
    "culmann": ({"c": _psf, "gamma": _pcf}, {"H_cr": _ft}),
    "taylor_stability": ({"c": _psf, "gamma": _pcf, "H": _ft}, {}),
    "bishop": ({"R": _ft}, {}),
    # Dynamics
    "gmax": ({"Vs": _fps, "gamma": _pcf}, _psf),
    "gmax_hardin": ({"sigma_m_eff": _psf}, _psf),
    "modulus_reduction": ({"sigma_m_eff": _psf}, {}),
    "damping_ratio": ({"sigma_m_eff": _psf}, {}),
    "depth_reduction": ({"z": _ft, "Vs12": _fps}, {}),
    "liquefaction_csr": ({"sigma_v": _psf, "sigma_v_eff": _psf, "z": _ft}, {}),
    "liquefaction_crr": ({"Vs1": _fps}, {"Vs1_star": _fps}),
}

_SLICE = {"b": _ft, "h": _ft, "c": _psf, "gamma": _pcf, "u": _psf}

# Things ``units`` should say that the tables above cannot.
_NOTES = {
    "bishop": "Each slice: b, h in ft; c, u in psf; gamma in pcf; alpha, phi "
              "in degrees.",
    "capillary_rise": "D10 in mm and C in cm2, as in the SI function.",
    "consolidation_time": "The result is in days.",
    "pmt_parameters": "volume and V0 in cm3, as on the probe.",
    "cv": "time in minutes; t50 and t90 in minutes.",
    "de_beer": "The two logarithms are of kip and in.",
    "slug_test": "T0 in seconds.",
    "flow_net": "The default L is 1 ft, so the flow is per ft of length.",
    "cbr_test": "2_54 and 5_08 in the names are mm: 0.1 in and 0.2 in.",
    "field_cbr_test": "2_54 and 5_08 in the names are mm: 0.1 in and 0.2 in.",
    "dcp_cbr": "dcpi is per blow.",
    "settlement_schmertmann": "layers and the layers of the result in ft, "
                              "their Es in psf.",
    "density": "Unit weights in pcf. mass in lbm and volume in ft3.",
    "spt_n60": "N in blows per ft.",
    "sieve_ana": "Metric: openings in mm (or names such as '#4'), mass in g.",
    "hydro_ana": "Metric: diameter in mm, Ws in g, T in degrees Celsius.",
    "specific_gravity": "Metric: Ms in g, Vs in cm3.",
    "constant_head": "Metric: cm, cm2, cm3 and s; k in cm/s.",
    "falling_head": "Metric: cm, cm2 and s; k in cm/s.",
    "grain_size_plot": "Metric: diameter in mm.",
    "process_combined_data": "Metric: sizes in mm.",
    "SoilProfile": "Depths in ft, stresses in psf. Takes us.Soil layers.",
    "Soil": "gamma, gamma_sat in pcf; c, Su, Es in psf; k in ft/day.",
    "settlement_secondary": "t1 and t2 in the same unit, any.",
    "read_csv": "Numbers as they are in the file.",
    "read_ags": "Numbers and units as they are in the file.",
    "read_gef": "Numbers and units as they are in the file.",
}

# No unit goes in or out, any consistent unit works, or metric by ASTM.
_SAME = (
    "void_ratio", "porosity", "saturation", "water_content",
    "specific_gravity", "relative_density", "atterberg", "activity",
    "liquidity_index", "classify_uscs", "classify_aashto", "classify_usda",
    "plasticity_chart", "texture_triangle", "sieve_ana", "hydro_ana",
    "grain_d10", "grain_d30", "grain_d60", "grain_Cu", "grain_Cc",
    "process_combined_data", "grain_size_plot", "liquid_limit_test",
    "flow_curve_plot", "compression_index", "constant_head", "falling_head",
    "spt_n60", "spt_n160cs", "spt_dr", "cpt_ic", "cpt_sbt", "cpt_sbt_plot",
    "newmark_influence", "critical_gradient", "bearing_factors",
    "time_factor", "consolidation_degree", "K0", "Ka", "Kp",
    "liquefaction_fos", "magnitude_scaling_factor", "liquefaction_chart",
    "response_spectrum", "mesh", "log_plot", "stress_plot",
    "read_csv", "read_ags", "read_gef",
)

_SI_ONLY = {
    **{name: "Its axes are in SI units." for name in (
        "oedometer_plot", "cv_plot", "mohr_circle", "direct_shear_plot",
        "proctor_plot", "cbr_plot", "permeability_plot", "plt_plot",
        "earth_pressure_plot", "gmax_curves_plot", "bearing_capacity_plot",
        "stress_isobar_plot", "taylor_chart_plot", "settlement_time_plot")},
    "CPT": "A geoeq.CPT holds metres and kPa. Convert its arrays with "
           "us.convert(cpt.qc, 'kPa', 'psf').",
}

# Defaults that mean "per unit length" and so are not converted.
_DEFAULTS = {"flow_net": {"L": 1.0}}

_SI_WORDS = re.compile(
    r"\d\s?m\b|\bmm\b|\bcm\b|\bmet(?:re|er)s?\b|\bkPa\b|\bkN\b|\bMPa\b")


def _rounded(value: Any) -> Any:
    """A converted default, short enough to read in the signature."""
    return _scale(value, 1) if np.ndim(value) else float(f"{value:.4g}")


def _wrap(name: str):
    si_func = getattr(_si, name)
    args, results = _WRAPPED[name]
    to_si = {k: _factor(us, si) for k, (us, si) in args.items()}
    if isinstance(results, dict):
        from_si = {k: _factor(si, us) for k, (us, si) in results.items()}
    else:
        from_si = _factor(results[1], results[0]) if results else None
    si_signature = inspect.signature(si_func)
    own_defaults = _DEFAULTS.get(name, {})

    params = []
    for p in si_signature.parameters.values():
        p = p.replace(annotation=inspect.Parameter.empty)
        if p.name in own_defaults:
            p = p.replace(default=own_defaults[p.name])
        elif (p.name in to_si and p.default is not p.empty
                and p.default is not None):
            p = p.replace(default=_rounded(p.default / to_si[p.name]))
        params.append(p)

    @functools.wraps(si_func)
    def func(*a, **kw):
        given = si_signature.bind(*a, **kw).arguments
        for key, value in own_defaults.items():
            given.setdefault(key, value)
        for key in given:
            if key in to_si:
                given[key] = _scale(given[key], to_si[key])
        if name in _BEFORE:
            _BEFORE[name](given)
        try:
            out = si_func(**given)
        except ValueError as err:
            if _SI_WORDS.search(str(err)):
                raise ValueError(
                    f"{err} [geoeq.us converted your input; this message is "
                    "in SI units]") from None
            raise
        if isinstance(out, dict):
            if isinstance(from_si, dict):
                out = {k: _scale(v, from_si[k]) if k in from_si else v
                       for k, v in out.items()}
        elif isinstance(from_si, dict):
            # One pair for all: a number from a function that may also
            # return a dict (plt_subgrade_modulus), or a pure number.
            if name == "plt_subgrade_modulus":
                out = _scale(out, from_si["ks"])
        elif from_si is not None:
            out = _scale(out, from_si)
        if name == "consolidation_time":
            out = out / _DAY
        if name in _AFTER:
            out = _AFTER[name](out)
        return out

    func.__signature__ = si_signature.replace(
        parameters=params, return_annotation=inspect.Signature.empty)
    func.__annotations__ = {}
    func.__module__ = __name__
    first = (inspect.getdoc(si_func) or "").strip().split("\n\n")[0]
    func.__doc__ = (
        f"{' '.join(first.split())}\n\nUS customary units:\n\n{_describe(name)}"
        f"\n\nSee ``geoeq.{name}`` for the method, the meaning of the "
        "arguments and the\nreferences. The units given there are SI.")
    return func


# --- Input and output that a plain table cannot describe --------------

def _bishop_slices(given: dict) -> None:
    given["slices"] = [
        {k: _scale(v, _factor(*_SLICE[k])) if k in _SLICE else v
         for k, v in s.items()} for s in given["slices"]]


def _schmertmann_layers(out: dict) -> dict:
    ft, psf = _factor("m", "ft"), _factor("kPa", "psf")
    out["layers"] = [
        {**layer, "top": layer["top"] * ft, "bot": layer["bot"] * ft,
         "Es": layer["Es"] * psf, "dS": layer["dS"] * ft / psf}
        for layer in out["layers"]]
    return out


def _de_beer_logs(out: dict) -> dict:
    out["log_load_at_failure"] = float(np.log10(out["Qu_de_beer"]))
    out["log_settlement_at_failure"] = float(
        np.log10(out["settlement_at_failure"]))
    return out


_BEFORE = {"bishop": _bishop_slices}
_AFTER = {"settlement_schmertmann": _schmertmann_layers,
          "de_beer": _de_beer_logs}


def _describe(name: str) -> str:
    args, results = _WRAPPED.get(name, ({}, {}))
    lines = [f"    {k}: {pair[0]}" for k, pair in args.items()]
    if isinstance(results, dict):
        lines += [f"    -> {k}: {pair[0]}" for k, pair in results.items()]
    elif results:
        lines.append(f"    -> {results[0]}")
    if name in _NOTES:
        lines.append(f"    {_NOTES[name]}")
    if name in _WRAPPED:
        lines.append("    Anything not listed has no unit, or is in degrees, "
                     "% or as named.")
    return "\n".join(lines or ["    No units, or any consistent unit."])


def units(name: str) -> str:
    """The US units of a function's arguments and results, as text.

    Examples
    --------
    >>> from geoeq import us
    >>> print(us.units("culmann"))
        c: psf
        gamma: pcf
        -> H_cr: ft
        Anything not listed has no unit, or is in degrees, % or as named.
    """
    if name not in __all__:
        return __getattr__(name)    # explains why, or that it is unknown
    return _describe(name)


# ---------------------------------------------------------------------
# Functions and classes with their own US version
# ---------------------------------------------------------------------
def density(Gs=None, e=None, S=None, mass=None, volume=None, kind="bulk"):
    """Unit weight of soil in pcf.

    From ``Gs`` and ``e`` (and ``S`` for ``kind='bulk'``), or from ``mass``
    (lbm) and ``volume`` (ft3). See ``geoeq.density``.

    Examples
    --------
    >>> from geoeq import us
    >>> round(us.density(Gs=2.70, e=0.60, kind="dry"), 1)
    105.3
    """
    return _si.density(
        Gs=Gs, e=e, S=S, mass=_scale(mass, _LBM),
        volume=_scale(volume, _FT ** 3), kind=kind, unit="pcf")


_PCF = _factor("kN/m3", "pcf")


@dataclass
class Soil(_Soil):
    """A soil layer in US units, for ``geoeq.us.SoilProfile``.

    ``gamma`` and ``gamma_sat`` in pcf; ``c``, ``Su`` and ``Es`` in psf;
    ``k`` in ft/day. The other fields have no unit or are in degrees.
    """

    gamma: float = 115.0

    units: ClassVar[str] = "US"
    _gamma_w: ClassVar[float] = GAMMA_WATER * _PCF
    _sat_increment: ClassVar[float] = 10.0


class SoilProfile(_SoilProfile):
    """Layered soil profile in US units: depths in ft, stresses in psf.

    Takes ``geoeq.us.Soil`` layers and works like ``geoeq.SoilProfile``.
    ``dz`` in ``plot`` and ``mesh`` is in ft.

    Examples
    --------
    >>> from geoeq import us
    >>> p = us.SoilProfile([
    ...     (0, 10, us.Soil("Sand", gamma=110)),
    ...     (10, 30, us.Soil("Clay", gamma=115, gamma_sat=122)),
    ... ], water_table=10)
    >>> round(p.total_stress(20))
    2320
    """

    units = "US"
    _gamma_w = GAMMA_WATER * _PCF
    _length_unit = "ft"
    _stress_unit = "psf"


for _name in _WRAPPED:
    globals()[_name] = _wrap(_name)
for _name in _SAME:
    globals()[_name] = getattr(_si, _name)
del _name

__all__ = ["convert", "units", "density", "Soil", "SoilProfile",
           *_WRAPPED, *_SAME]


def __getattr__(name: str) -> Any:
    if name in _SI_ONLY:
        raise AttributeError(
            f"{name} is only in SI units: use geoeq.{name}. {_SI_ONLY[name]}")
    raise AttributeError(f"module 'geoeq.us' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
