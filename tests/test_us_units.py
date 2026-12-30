"""geoeq.us against conversions and US hand calculations made here."""

import inspect
import math
import re

import numpy as np
import pytest

import geoeq as ge
from geoeq import us

# Size of each unit in m, kN, kPa, s, written out here on purpose: the test
# must not take its conversions from the code under test.
SIZE = {
    "ft": 0.3048, "in": 0.0254, "ft2": 0.09290304, "in2": 6.4516e-4,
    "lb": 0.0044482216, "kip": 4.4482216,
    "psf": 0.0478802590, "ksi": 6894.75729, "pcf": 0.157087464,
    "pci": 271.447138, "lb/ft": 0.0145939029,
    "lb.ft": 0.00135581795, "kip.ft": 1.35581795, "lb.ft/ft": 0.0044482216,
    "ft/s": 0.3048, "ft/day": 3.52777778e-6, "ft3/day": 3.27741280e-7,
    "ft2/day": 1.07526667e-6, "kip.s/ft": 14.5939029,
    "1/kip": 1 / 4.4482216, "in/kip": 0.0254 / 4.4482216,
    "1/(in^0.5.kip)": 1 / (math.sqrt(0.0254) * 4.4482216),
    "in^0.5/kip": math.sqrt(0.0254) / 4.4482216,
    # SI
    "m": 1, "cm": 0.01, "mm": 0.001, "m2": 1, "cm2": 1e-4, "mm2": 1e-6,
    "kN": 1, "kPa": 1, "GPa": 1e6, "kN/m3": 1, "kN/m": 1, "kN.m": 1,
    "kN.m/m": 1, "m/s": 1, "m3/s": 1, "m2/s": 1, "cm2/min": 1e-4 / 60,
    "kN.s/m": 1, "1/kN": 1, "mm/kN": 1e-3, "1/(mm^0.5.kN)": 1e-3 ** -0.5,
    "mm^0.5/kN": 1e-3 ** 0.5,
}
LOAD = [200, 400, 600, 800, 1000, 1100]
MOVE = [1.0, 2.2, 3.8, 6.5, 14.0, 40.0]
S_LOG = [25, 50, 100, 200, 400, 800, 1600]
E_LOG = [0.90, 0.892, 0.875, 0.83, 0.74, 0.64, 0.54]
_T = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240, 480, 1440])


def _settling(t):
    Tv = 0.02 * np.asarray(t)
    m = np.arange(400)[:, None]
    M = np.pi / 2 * (2 * m + 1)
    return 0.1 + 1.5 * (1 - (2 / M ** 2 * np.exp(-M ** 2 * Tv)).sum(axis=0)) \
        + 0.02 * np.log10(1 + np.asarray(t) / 200)


# One SI call of every function that converts.
CALLS = {
    "sensitivity": dict(Su_undisturbed=60, Su_remolded=15),
    "direct_shear": dict(normal_stress=[50, 100, 200],
                         shear_stress=[40, 68, 126]),
    "triaxial": dict(sigma3=[50, 100, 200], delta_sigma=[150, 260, 480]),
    "unconfined": dict(qu=120.0),
    "oedometer": dict(stress=S_LOG, void_ratio=E_LOG),
    "preconsolidation": dict(stress=S_LOG, void_ratio=E_LOG),
    "cv": dict(time=_T, deformation=_settling(_T), H_dr=1.27),
    "proctor": dict(water_content=[8, 10, 12, 14, 16],
                    dry_density=[17.1, 18.0, 18.4, 18.1, 17.2]),
    "zav_line": dict(Gs=2.7), "saturation_line": dict(Gs=2.7, S=0.8),
    "relative_compaction": dict(gamma_d=17.8, gamma_d_max=18.5),
    "cbr_test": dict(penetration=[0, 1, 2, 3, 4, 5, 6],
                     load=[0, 1.5, 2.8, 3.9, 4.8, 5.5, 6.0]),
    "spt_n160": dict(N60=15, sigma_v=150.0),
    "spt_friction_angle": dict(N=20, sigma_v=120.0, method="kulhawy"),
    "spt_su": dict(N60=12, PI=25), "spt_modulus": dict(N=20),
    "cpt_normalize": dict(qt=5000.0, fs=50.0, sigma_v=100.0,
                          sigma_v_eff=60.0, u2=80.0, u0=40.0),
    "cpt_friction_angle": dict(qt=8000.0, sigma_v_eff=100.0),
    "cpt_su": dict(qt=900.0, sigma_v=100.0),
    "cpt_dr": dict(qc=8000.0, sigma_v_eff=100.0),
    "cpt_modulus": dict(qt=1200.0, sigma_v=100.0, Ic=2.8, sigma_v_eff=60.0),
    "vane_su": dict(T=0.05, D=0.0635, H=0.127),
    "vane_correction": dict(Su_fvt=40.0, PI=40),
    "vane_remolded": dict(T_peak=0.05, T_remolded=0.01, D=0.0635, H=0.127),
    "pmt_parameters": dict(
        pressure=[25, 50, 100, 200, 300, 400, 500, 600, 700],
        volume=[70, 90, 100, 110, 120, 130, 150, 210, 380]),
    "pmt_modulus": dict(Em=8000.0),
    "pmt_su": dict(pL=900.0, p0=80.0),
    "pmt_bearing": dict(pL=900.0, p0=60.0, sigma_v=30.0, soil="clay",
                        De=1.5, B=2.0),
    "pmt_settlement": dict(q=150.0, B=2.0, Em=8000.0, De=1.0),
    "pmt_ko": dict(p0=80.0, sigma_v=120.0, u0=30.0),
    "plt_bearing": dict(pressure=[50, 100, 150, 200, 250, 300, 350],
                        settlement=[1, 2, 3.1, 4.4, 7.5, 13, 22]),
    "plt_subgrade_modulus": dict(pressure=[50.0, 100.0],
                                 settlement=[1.0, 2.1]),
    "plt_settlement_correction": dict(s_plate=5.0, B_plate=0.3,
                                      B_foundation=2.0),
    "plt_elastic_modulus": dict(pressure=200.0, settlement=4.0),
    "field_cbr_test": dict(penetration=[0, 1, 2, 3, 4, 5, 6],
                           load=[0, 1.5, 2.8, 3.9, 4.8, 5.5, 6.0]),
    "dcp_cbr": dict(dcpi=12.0),
    "slug_test": dict(r=0.025, R=0.05, Le=1.5, T0=600),
    "pumping_test_confined": dict(Q=0.02, h1=15, h2=17, r1=10, r2=40, H=12),
    "pumping_test_unconfined": dict(Q=0.02, h1=15, h2=17, r1=10, r2=40),
    "lefranc_test": dict(Q=1e-4, H=2.0, D=0.1, L=1.0),
    "davisson": dict(load=LOAD, settlement=MOVE, diameter=300, length=15000,
                     area=90000, elastic_modulus=30),
    "chin": dict(load=LOAD, settlement=MOVE),
    "de_beer": dict(load=LOAD, settlement=MOVE),
    "hansen_80": dict(load=[500, 700, 850, 920, 960],
                      settlement=[5, 10, 20, 30, 40]),
    "fhwa_5_percent": dict(load=LOAD, settlement=MOVE, diameter=600),
    "case_method": dict(F1=2000, F2=300, v1=2.0, v2=0.3, impedance=900),
    "hiley": dict(hammer_weight=40, drop_height=1.2, efficiency=0.8,
                  set_per_blow=0.005, elastic_compression=0.01,
                  pile_weight=30, restitution=0.4),
    "danish_formula": dict(hammer_weight=40, drop_height=1.2, efficiency=0.8,
                           set_per_blow=0.005, pile_length=15,
                           pile_area=0.09, pile_modulus=30e6),
    "enr": dict(hammer_weight=40, drop_height=1.2, set_per_blow=0.005),
    "pile_impedance": dict(elastic_modulus=30e6, area=0.09, wave_speed=3800),
    "beta_integrity": dict(force_down=2000, force_up=-200,
                           shaft_resistance=100),
    "pile_length_ratio": dict(measured_length=14.2, known_length=15.0),
    "total_stress": dict(gamma=[18.0, 19.0], depth=[2.0, 3.0]),
    "pore_pressure": dict(z=np.array([1.0, 5.0]), z_w=2.0),
    "effective_stress": dict(sigma=100.0, u=40.0),
    "capillary_rise": dict(D10=0.05, e=0.7),
    "boussinesq_point": dict(P=500, z=2.0, r=1.0),
    "boussinesq_line": dict(q=100, z=2.0, x=1.0),
    "boussinesq_strip": dict(q=100, B=2.0, z=2.0, x=0.5),
    "boussinesq_circular": dict(q=100, R=2.0, z=2.0),
    "boussinesq_rect": dict(q=100, B=2.0, L=3.0, z=2.0, position="centre"),
    "westergaard_point": dict(P=500, z=2.0, r=1.0),
    "stress_2to1": dict(q=100, B=2.0, L=3.0, z=2.0),
    "stress_bulb": dict(P=500, z_range=(0.5, 5.0), r_range=(-3.0, 3.0), n=4),
    "darcy_flow": dict(k=1e-5, i=0.2, A=3.0),
    "hydraulic_gradient": dict(dh=2.0, L=10.0),
    "equivalent_k": dict(k_layers=[1e-5, 1e-7], H_layers=[2.0, 3.0],
                         direction="vertical"),
    "flow_net": dict(Nf=4, Nd=10, k=1e-5, dh=5.0, L=20.0),
    "bearing_capacity": dict(c=10, gamma=18, Df=1.2, B=2.0, phi=28, L=3.0,
                             gamma_above=17, water_table="at_base"),
    "bearing_allowable": dict(q_u=900.0),
    "bearing_shape_factors": dict(B=2.0, L=3.0, phi=30),
    "bearing_depth_factors": dict(Df=1.0, B=2.0, phi=30),
    "bearing_inclination_factors": dict(beta=10, phi=30, c=5),
    "settlement_immediate": dict(q=150, B=2.0, Es=20000,
                                 shape="flexible_centre", L=4.0),
    "settlement_primary": dict(Cc=0.3, e0=0.9, H=3.0, sigma0=60.0,
                               delta_sigma=80.0, Cr=0.05, sigma_pc=90.0),
    "settlement_secondary": dict(C_alpha=0.01, H=3.0, t1=1.0, t2=30.0),
    "settlement_schmertmann": dict(
        q_net=150, B=2.0, Es=[8000, 12000], layers=[(0, 1.5), (1.5, 4.0)],
        Df=1.0, t_years=5),
    "consolidation_time": dict(U=0.9, Hdr=2.0, cv=1e-7),
    "earth_pressure": dict(gamma=18, H=5.0, phi=30, c=5, surcharge=10,
                           water_table=2.0),
    "tension_crack_depth": dict(c=15, gamma=18, phi=20),
    "wall_overturning": dict(resisting_moments=[200, 100],
                             driving_moments=[120]),
    "wall_sliding": dict(horizontal_forces=[80], vertical_forces=[150, 60],
                         delta=20, c_base=15, B=3.0, Pp=10),
    "wall_bearing": dict(V=200, M_net=50, B=3.0, q_ult=600),
    "sheet_pile": dict(gamma=18, H=4.0, phi=32, c=2, water_table=2.0),
    "pile_end_bearing": dict(phi=33, sigma_v_eff=150),
    "pile_skin_friction": dict(Su=50, sigma_v_eff=100, method="lambda", L=15),
    "pile_capacity": dict(D=0.4, L=15.0, q_p=3000, f_s=40),
    "pile_settlement": dict(Q_w=500, Q_p=200, Q_s=300, D=0.4, L=15.0,
                            Es=20000, qp_ult=4000, Cp=0.03),
    "pile_group_efficiency": dict(n=3, m=3, D=0.4, s=1.2),
    "infinite_slope": dict(phi=30, beta=20, c=5, gamma=18, H=3.0,
                           seepage=True, gamma_sat=20),
    "culmann": dict(c=20, phi=15, gamma=18, beta=60),
    "taylor_stability": dict(phi=10, c=20, gamma=18, H=6.0, beta=45),
    "bishop": dict(slices=[
        dict(b=1.0, h=1.5, alpha=-5, c=10, phi=20, gamma=18, u=3),
        dict(b=1.5, h=3.0, alpha=15, c=10, phi=20, gamma=18, u=9),
        dict(b=1.0, h=2.0, alpha=40, c=12, phi=18)]),
    "gmax": dict(Vs=200, gamma=19),
    "gmax_hardin": dict(e=0.7, sigma_m_eff=100, soil_type="clay", PI=20),
    "modulus_reduction": dict(strain=0.001, sigma_m_eff=200),
    "damping_ratio": dict(strain=0.001, sigma_m_eff=200),
    "depth_reduction": dict(z=8.0, method="cetin_2004", Mw=7.0, amax=0.3,
                            Vs12=180),
    "liquefaction_csr": dict(amax=0.25, sigma_v=120, sigma_v_eff=70, z=6.0,
                             Mw=7.0),
    "liquefaction_crr": dict(Vs1=170, FC=10, method="andrus_stokoe_2000"),
}
SLICE = {"b": ("ft", "m"), "h": ("ft", "m"), "c": ("psf", "kPa"),
         "u": ("psf", "kPa"), "gamma": ("pcf", "kN/m3")}


def to_us(value, pair):
    us_unit, si_unit = pair
    f = SIZE[si_unit] / SIZE[us_unit]
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return type(value)(to_us(v, pair) for v in value)
    return value * f


def same(a, b, what):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k], f"{what}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b)
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{what}[{i}]")
    elif a is None or isinstance(a, (str, bool)):
        assert a == b, what
    else:
        # The preconsolidation pressure comes from a curve fit and a search
        # on a grid, so it moves a little with the numbers it starts from.
        rtol = 3e-3 if what == "preconsolidation.pc" else 1e-6
        np.testing.assert_allclose(b, a, rtol=rtol, atol=1e-9, err_msg=what)


def test_every_public_function_is_accounted_for():
    public = {n for n in dir(ge) if not n.startswith("_")
              and callable(getattr(ge, n))}
    groups = [set(us._WRAPPED), set(us._SAME), set(us._SI_ONLY),
              {"density", "Soil", "SoilProfile"}]
    assert sum(len(g) for g in groups) == len(set().union(*groups))
    assert set().union(*groups) == public
    assert set(CALLS) == set(us._WRAPPED)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_same_answer_as_si(name):
    args, results = us._WRAPPED[name]
    si_call = CALLS[name]
    us_call = {k: to_us(v, args[k]) if k in args else v
               for k, v in si_call.items()}
    if name == "bishop":
        us_call["slices"] = [
            {k: to_us(v, SLICE[k]) if k in SLICE else v for k, v in s.items()}
            for s in si_call["slices"]]
    want = getattr(ge, name)(**si_call)
    got = getattr(us, name)(**us_call)

    if isinstance(want, dict):
        want = {k: to_us(v, results[k]) if k in results else v
                for k, v in want.items()}
        if name == "de_beer":
            want["log_load_at_failure"] -= math.log10(4.4482216)
            want["log_settlement_at_failure"] -= math.log10(25.4)
        if name == "settlement_schmertmann":
            for layer in want["layers"]:
                layer["top"] /= 0.3048
                layer["bot"] /= 0.3048
                layer["Es"] /= 0.0478802590
                layer["dS"] *= 0.0478802590 / 0.3048
    elif name == "consolidation_time":
        want /= 86400
    elif results:
        want = to_us(want, results)
    same(want, got, name)


# --- The SI unit in the table is the one the SI docstring states -------

TOKEN = re.compile(
    r"kN\*s/m|kN\.m/m|kN[·*.]m(?!/)|kN/m\^2 = kPa|kN/m\^3|kN/m³|kN/m|kN|GPa|"
    r"kPa|mm²|mm\^2|mm|cm²|cm³|cm|m\^2/s|m\^2|m²/s|m³/s|m/s|m\b")
STAYS_METRIC = {("capillary_rise", "D10"), ("pmt_parameters", "volume"),
                ("pmt_parameters", "V0")}
PLAIN = str.maketrans({"²": "2", "³": "3", "^": "", "·": ".", "*": "."})


def documented_units(name):
    """{argument: unit} from the 'Parameters' part of the SI docstring."""
    doc = inspect.getdoc(getattr(ge, name))
    if "Parameters\n" not in doc:
        return {}
    part = re.split(r"\n(?:Returns|References?|Examples|Notes|Raises)\n",
                    doc.split("Parameters\n", 1)[1])[0]
    found = {}
    for m in re.finditer(
            r"^(\w[\w, ]*?) ?: .*\n((?:(?:    .*)?\n?)*)", part, re.M):
        for bracket in re.findall(r"\(([^()]*)\)", m[2]):
            if "=" in bracket and "GPa" in bracket:
                unit = "GPa"
            else:
                tok = TOKEN.match(bracket.strip())
                unit = tok and tok[0].translate(PLAIN).replace(
                    "kN/m2 = kPa", "kPa")
            if unit:
                for arg in m[1].split(","):
                    found.setdefault(arg.strip(), unit)
                break
    return found


@pytest.mark.parametrize("name", sorted(CALLS))
def test_table_agrees_with_the_si_docstring(name):
    table = {k: si for k, (_, si) in us._WRAPPED[name][0].items()}
    for arg, unit in documented_units(name).items():
        if (name, arg) in STAYS_METRIC:
            assert arg in us.units(name)
            continue
        assert table.get(arg) == unit, (name, arg)


def test_docstring_check_reads_enough():
    # Guards the check above against silently finding nothing.
    checked = sum(len(documented_units(n)) for n in CALLS)
    assert checked > 150


# --- US hand calculations ----------------------------------------------

def test_stresses_by_hand():
    assert us.total_stress(120, 10) == pytest.approx(1200)
    assert us.total_stress([110, 125], [5, 8]) == pytest.approx(1550)
    assert us.pore_pressure(20, z_w=10) == pytest.approx(624, rel=1e-3)
    # 3 P / (2 pi z^2) under a 10 kip load at 5 ft
    assert us.boussinesq_point(10_000, 5) == pytest.approx(
        3 * 10_000 / (2 * math.pi * 25))
    assert us.stress_2to1(2000, 5, 10, 5) == pytest.approx(
        2000 * 50 / (10 * 15))


def test_terzaghi_bearing_capacity_by_hand():
    # Undrained strip: qu = 5.7 Su + gamma Df
    q = us.bearing_capacity(c=1000, gamma=120, Df=4, B=6, phi=0,
                            method="terzaghi")
    assert q["q_u"] == pytest.approx(5.7 * 1000 + 120 * 4, rel=2e-3)


def test_bearing_capacity_with_water_uses_62_4_pcf():
    # Vesic without shape or depth factors: phi = 30 gives Nq 18.4, Ny 22.4
    kw = dict(c=0, Df=3, B=5, phi=30, method="vesic", shape=False,
              depth=False)
    assert us.bearing_capacity(gamma=125, water_table="at_base", **kw)[
        "q_u"] == pytest.approx(
            375 * 18.40 + 0.5 * (125 - 62.4) * 5 * 22.40, rel=1e-3)


def test_consolidation_settlement_by_hand():
    # Cc H / (1 + e0) log(2) = 0.3 * 10 / 2 * 0.30103 ft = 5.42 in
    assert us.settlement_primary(
        Cc=0.3, e0=1.0, H=10, sigma0=1000, delta_sigma=1000) == pytest.approx(
            12 * 1.5 * math.log10(2))
    # Tv90 = 0.848; Hdr 5 ft and cv 0.1 ft2/day: 212 days
    assert us.consolidation_time(0.9, Hdr=5, cv=0.1) == pytest.approx(
        212, rel=2e-3)


def test_elastic_settlement_by_hand():
    # q B (1 - mu^2) / Es * Ip, in inches
    assert us.settlement_immediate(
        3000, 6, 400_000, mu=0.3, Ip=0.88) == pytest.approx(
            12 * 3000 * 6 * 0.91 / 400_000 * 0.88)


def test_active_force_by_hand():
    # 0.5 Ka gamma H^2 = 0.5 / 3 * 120 * 15^2 = 4500 lb/ft at H / 3
    p = us.earth_pressure(gamma=120, H=15, phi=30)
    assert p["P_total"] == pytest.approx(4500)
    assert p["h_point"] == pytest.approx(5)
    assert p["sigma_bot"] == pytest.approx(600)


def test_wall_pressure_by_hand():
    # V/B (1 +- 6e/B): e = 1 ft, B = 10 ft, V = 10 000 lb/ft
    w = us.wall_bearing(10_000, 10_000, 10)
    assert w["e"] == pytest.approx(1)
    assert w["q_max"] == pytest.approx(1600)
    assert w["q_min"] == pytest.approx(400)


def test_pile_capacity_by_hand():
    # 1 ft pile, 40 ft: tip pi/4 * 100 ksf, shaft pi * 40 * 1 ksf
    p = us.pile_capacity(D=1, L=40, q_p=100_000, f_s=1000, FS=2)
    assert p["Q_p"] == pytest.approx(math.pi / 4 * 100)
    assert p["Q_s"] == pytest.approx(math.pi * 40)
    assert p["Q_all"] == pytest.approx((math.pi / 4 * 100 + math.pi * 40) / 2)


def test_davisson_offset_is_0_15_inch_plus_d_over_120():
    load = np.array([0.0, 50, 100, 150, 200, 210])
    move = np.array([0.0, 0.1, 0.22, 0.4, 0.9, 2.0])
    d = us.davisson(load, move, diameter=12, length=40, area=113.1,
                    elastic_modulus=4000)
    assert d["elastic_compression_offset"] == pytest.approx(0.15 + 12 / 120)
    # Intersection of the offset line with the curve between 150 and 200 kip
    pl_ae = 40 * 12 / (113.1 * 4000)
    Q = np.linspace(150, 200, 200001)
    gap = np.interp(Q, load, move) - (0.25 + Q * pl_ae)
    assert d["Qu_davisson"] == pytest.approx(Q[np.argmin(abs(gap))], rel=1e-4)


def test_enr_formula_as_published():
    # Qa = 2 W h / (s + 1), W in kip, h in ft, s in in (12 / 6 = 2)
    assert us.enr(5, 3, 0.25)["Qa_enr"] == pytest.approx(2 * 5 * 3 / 1.25)


def test_dynamics_by_hand():
    # gamma / g Vs^2 with g = 32.2 ft/s2
    assert us.gmax(600, 115) == pytest.approx(115 / 32.2 * 600 ** 2, rel=2e-3)
    # rd = 1 - 0.00765 z at 20 ft
    assert us.depth_reduction(20, "liao_whitman_1986") == pytest.approx(
        1 - 0.00765 * 6.096)


def test_seepage_by_hand():
    assert us.darcy_flow(2, 0.5, 10) == pytest.approx(10)
    assert us.equivalent_k([1, 10], [4, 6]) == pytest.approx(6.4)
    # per ft of dam when L is left out
    assert us.flow_net(4, 10, k=1, dh=20) == pytest.approx(8)
    # Thiem: 1000 ft3/day, ln(4), 20 ft thick, 2 ft between the wells
    assert us.pumping_test_confined(1000, 48, 50, 25, 100, 20)[
        "k"] == pytest.approx(1000 * math.log(4) / (2 * math.pi * 20 * 2))


def test_vane_by_hand():
    # Su = T / (pi D^2 H / 2 + pi D^3 / 6), D = 2.5 in, H = 5 in
    D, H = 2.5 / 12, 5 / 12
    assert us.vane_su(30, 2.5, 5) == pytest.approx(
        30 / (math.pi * D ** 2 * H / 2 + math.pi * D ** 3 / 6))


def test_cbr_by_hand():
    # Standard loads on 3 in2: 1000 psi at 0.1 in and 1500 psi at 0.2 in
    r = us.cbr_test([0, 0.05, 0.1, 0.15, 0.2, 0.3],
                    [0, 200, 390, 520, 620, 700], area=3)
    assert r["CBR_2_54"] == pytest.approx(390 / 3000 * 100, rel=2e-3)
    assert r["load_2_54"] == pytest.approx(390)


def test_density_by_hand():
    assert us.density(Gs=2.70, e=0.60, kind="dry") == pytest.approx(
        2.70 * 62.43 / 1.6, rel=1e-4)
    assert us.density(mass=12, volume=0.1) == pytest.approx(120)


def test_correlations_keep_their_si_constants():
    # 6.4 kPa per blow at PI 15 is 133.7 psf
    assert us.spt_su(10, PI=15) == pytest.approx(1337, rel=1e-3)
    # Es = 500 (N + 15) kPa
    assert us.spt_modulus(15) == pytest.approx(15000 / 0.0478802590)
    # CN = 1 where the effective stress is pa
    assert us.spt_n160(20, us.convert(100, "kPa", "psf")) == pytest.approx(20)


# --- Profiles ----------------------------------------------------------

def _profile():
    return us.SoilProfile([
        (0, 10, us.Soil("Sand", gamma=110)),
        (10, 30, us.Soil("Clay", gamma=115, gamma_sat=122, c=500)),
    ], water_table=10)


def test_profile_by_hand():
    p = _profile()
    assert p.total_stress(20) == pytest.approx(1100 + 1220)
    assert p.pore_pressure(20) == pytest.approx(624, rel=1e-3)
    assert p.effective_stress(20) == pytest.approx(2320 - 624, rel=1e-3)
    assert p.layer_at(20).gamma_effective() == pytest.approx(59.6, abs=0.06)
    assert us.mesh(p, 5).tolist() == [0, 5, 10, 15, 20, 25, 30]


def test_profile_agrees_with_si_including_flooding():
    us_p = us.SoilProfile([(0, 20, us.Soil(gamma=115, gamma_sat=125))],
                          water_table=-5)
    si_p = ge.SoilProfile([(0, 6.096, ge.Soil(
        gamma=115 * SIZE["pcf"], gamma_sat=125 * SIZE["pcf"]))],
        water_table=-1.524)
    for depth in (0, 7, 20):
        for key, value in si_p.stress_at(depth * 0.3048).items():
            assert us_p.stress_at(depth)[key] == pytest.approx(
                value / SIZE["psf"], rel=1e-6)


def test_profile_plots_say_ft_and_psf():
    import matplotlib.pyplot as plt
    p = _profile()
    ax = p.plot().axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Stress (psf)", "Depth (ft)")
    assert us.log_plot({"B-1": p}).axes[0].get_ylabel() == "Depth (ft)"
    si = ge.SoilProfile([(0, 5, ge.Soil())])
    assert si.plot().axes[0].get_ylabel() == "Depth (m)"
    with pytest.raises(ValueError, match="mix"):
        ge.log_plot({"B-1": p, "B-2": si})
    plt.close("all")


def test_soils_of_the_other_system_are_refused():
    with pytest.raises(TypeError, match="units"):
        ge.SoilProfile([(0, 5, us.Soil(gamma=115))])
    with pytest.raises(TypeError, match="units"):
        us.SoilProfile([(0, 5, ge.Soil(gamma=18))])
    with pytest.raises(TypeError, match="units"):
        _profile().add_layer(30, 40, ge.Soil(gamma=18))


# --- Defaults, errors and help -----------------------------------------

def test_left_out_arguments_keep_the_si_default():
    assert us.gmax(us.convert(200, "m/s", "ft/s")) == pytest.approx(
        ge.gmax(200) / SIZE["psf"])
    assert inspect.signature(us.gmax).parameters["gamma"].default == \
        pytest.approx(18 / SIZE["pcf"], rel=1e-3)


def test_positional_arguments_and_lists():
    assert us.spt_n160([10, 20], [1000, 3000]).tolist() == pytest.approx(
        us.spt_n160(np.array([10, 20]), sigma_v=np.array([1000, 3000])))
    assert us.plt_subgrade_modulus(2000, 0.1) == pytest.approx(
        2000 / 144 / 0.1)      # psi per inch


def test_the_input_is_not_changed():
    slices = [dict(b=5.0, h=10.0, alpha=20, c=200, phi=20, gamma=120)]
    load = [100.0, 200.0, 300.0]
    us.bishop(slices)
    us.chin(load, [0.1, 0.25, 0.5], start_index=0)
    assert slices[0]["b"] == 5.0 and load == [100.0, 200.0, 300.0]


def test_convert():
    assert us.convert(1, "tsf", "psf") == pytest.approx(2000)
    assert us.convert(1, "ksi", "ksf") == pytest.approx(144)
    assert us.convert(1, "gpm", "ft3/day") == pytest.approx(192.5)
    assert us.convert([1, 2], "ft", "in") == pytest.approx([12, 24])
    assert us.convert(62.428, "pcf", "kN/m3") == pytest.approx(
        9.80665, rel=1e-4)
    with pytest.raises(ValueError, match="Cannot convert"):
        us.convert(1, "psf", "pcf")
    with pytest.raises(ValueError, match="Unknown unit"):
        us.convert(1, "furlong", "ft")


@pytest.mark.parametrize("unit", sorted(set(SIZE) & set(us._UNITS)))
def test_size_of_each_unit(unit):
    assert us._UNITS[unit][1] == pytest.approx(SIZE[unit], rel=1e-8)


def test_si_only_names_say_so():
    with pytest.raises(AttributeError, match="geoeq.mohr_circle"):
        us.mohr_circle
    with pytest.raises(AttributeError, match="convert"):
        us.CPT
    with pytest.raises(AttributeError, match="no attribute"):
        us.no_such_function


def test_errors_say_they_are_in_si():
    with pytest.raises(ValueError, match="SI units"):
        us.settlement_schmertmann(3000, 5, [2e5], layers=[(0, 4)])


def test_units_and_docstrings():
    for name in us.__all__:
        assert us.units(name).strip()
        assert getattr(us, name).__doc__
    assert "P_total: lb/ft" in us.units("earth_pressure")
    assert "Df: ft" in us.bearing_capacity.__doc__
    with pytest.raises(AttributeError):
        us.units("mohr_circle")
