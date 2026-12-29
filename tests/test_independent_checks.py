"""Checks that do not repeat the library's own formulas.

Each test compares a function with equilibrium, a numerical integration, a
separate derivation, or a value worked out by hand from the cited equation.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize

import geoeq as ge


# --- Stress distribution --------------------------------------------

@pytest.mark.parametrize("stress", [
    ge.boussinesq_point,
    ge.westergaard_point,
    lambda P, z, r: ge.westergaard_point(P, z, r, mu=0.3),
])
def test_point_load_stress_adds_up_to_the_load(stress):
    # Vertical equilibrium: the stress over a horizontal plane carries P.
    total, _ = quad(lambda r: stress(100, 2.0, r) * 2 * np.pi * r,
                    0, np.inf, limit=300)
    assert total == pytest.approx(100, rel=1e-4)


def _rect_stress_by_summation(q, B, L, z, x0, y0, n=400):
    """Boussinesq point loads summed over the area; B along x, L along y."""
    x = (np.arange(n) + 0.5) * B / n
    y = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(x, y)
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    s = 3 * q / (2 * np.pi * z ** 2) / (1 + r2 / z ** 2) ** 2.5
    return s.sum() * (B / n) * (L / n)


@pytest.mark.parametrize("position, x0, y0", [
    ("corner", 0, 0), ("centre", 1, 3), ("edge", 0, 3)])
def test_rectangle_matches_summed_point_loads(position, x0, y0):
    expected = _rect_stress_by_summation(100, 2, 6, 2, x0, y0)
    assert ge.boussinesq_rect(100, 2, 6, 2, position) == pytest.approx(
        expected, rel=1e-3)
    # The long edge is found whichever way round B and L are given.
    assert ge.boussinesq_rect(100, 6, 2, 2, position) == pytest.approx(
        expected, rel=1e-3)


# --- Small-strain stiffness -----------------------------------------

@pytest.mark.parametrize("soil, expected_MPa", [
    ("round_grained", 106.3),     # 6900 * 1.57^2 / 1.6 * 10 kPa
    ("angular_grained", 113.4),   # 3230 * 2.37^2 / 1.6 * 10 kPa
    ("clay", 113.4),
])
def test_gmax_hardin_hand_values(soil, expected_MPa):
    G = ge.gmax_hardin(e=0.6, sigma_m_eff=100, soil_type=soil)
    assert G / 1000 == pytest.approx(expected_MPa, rel=1e-3)


def test_gmax_hardin_implies_realistic_wave_speed():
    # Medium sand at 100 kPa: Vs is typically about 200-300 m/s.
    G = ge.gmax_hardin(e=0.6, sigma_m_eff=100)
    assert 200 < np.sqrt(G * 1000 / 1800) < 300


# --- Liquefaction: Cetin et al. (2004) rd ----------------------------

def test_cetin_rd_hand_value():
    # top = -23.013 - 2.949*0.3 + 0.999*7.5 + 0.0525*150 = -8.5302
    # den(10 m) = 16.258 + 0.201 exp(0.341* 9.361) = 21.150
    # den(0 m)  = 16.258 + 0.201 exp(0.341*19.361) = 164.35
    # rd = (1 - 8.5302/21.150) / (1 - 8.5302/164.35) = 0.629
    rd = ge.depth_reduction(10, "cetin_2004", Mw=7.5, amax=0.3, Vs12=150)
    assert rd == pytest.approx(0.629, abs=0.002)


def test_cetin_rd_behaves_like_a_reduction_factor():
    rd = [ge.depth_reduction(z, "cetin_2004", Mw=7.0, amax=0.25, Vs12=180)
          for z in np.arange(0, 30.5, 0.5)]
    assert rd[0] == pytest.approx(1.0)
    assert all(a > b for a, b in zip(rd[:-1], rd[1:]))
    assert max(abs(np.diff(rd))) < 0.06     # no jump at 20 m
    assert rd[-1] > 0


@pytest.mark.parametrize("kw", [{}, {"amax": 0.3}, {"Vs12": 150}])
def test_cetin_rd_needs_amax_and_vs12(kw):
    with pytest.raises(ValueError, match="amax"):
        ge.depth_reduction(10, "cetin_2004", **kw)


# --- Slope stability: Taylor ------------------------------------------

def _log_spiral_m(phi, beta):
    """m = c/(gamma*H) at collapse, log-spiral through the toe.

    Upper-bound limit analysis (Chen 1975), derived independently of
    Taylor's friction-circle table.
    """
    b, t = np.radians(beta), np.tan(np.radians(phi))

    def Ns(x):
        t0, th = x
        if not 0 < t0 < th < np.pi:
            return 1e3
        E = np.exp((th - t0) * t)
        h = np.sin(th) * E - np.sin(t0)
        if h <= 0:
            return 1e3
        l = (np.sin(th - t0) / np.sin(th)
             - np.sin(th + b) / (np.sin(th) * np.sin(b)) * h)
        if l < 0:
            return 1e3
        f1 = ((3 * t * np.cos(th) + np.sin(th)) * E ** 3
              - (3 * t * np.cos(t0) + np.sin(t0))) / (3 * (1 + 9 * t * t))
        f2 = l * (2 * np.cos(t0) - l) * np.sin(t0) / 6
        f3 = (E * (np.sin(th - t0) - l * np.sin(th))
              * (np.cos(t0) - l + np.cos(th) * E) / 6)
        w = f1 - f2 - f3
        return (E * E - 1) / (2 * t * w) * h if w > 0 else 1e3

    # Coarse grid to find a valid mechanism, then refine from the best one.
    start = min(((a, c) for a in np.radians(np.arange(2, 90, 2))
                 for c in np.radians(np.arange(20, 130, 2))), key=Ns)
    best = minimize(Ns, start, method="Nelder-Mead",
                    options={"xatol": 1e-7, "fatol": 1e-7}).fun
    assert best < 500, "no valid mechanism found"
    return 1 / best


@pytest.mark.parametrize("phi", [5, 10, 15, 20, 25, 30])
@pytest.mark.parametrize("beta", [45, 60, 75, 90])
def test_taylor_matches_log_spiral(phi, beta):
    m = ge.taylor_stability(phi, c=20, gamma=18, H=5, beta=beta)["m"]
    assert m == pytest.approx(_log_spiral_m(phi, beta), abs=0.003)


@pytest.mark.parametrize("phi, beta", [(10, 30), (20, 30), (25, 30), (10, 15)])
def test_taylor_matches_log_spiral_flat_slopes(phi, beta):
    m = ge.taylor_stability(phi, c=20, gamma=18, H=5, beta=beta)["m"]
    assert m == pytest.approx(_log_spiral_m(phi, beta), abs=0.003)


@pytest.mark.parametrize("beta, m", [(30, 0.181), (60, 0.191), (90, 0.261)])
def test_taylor_phi_zero_classic_values(beta, m):
    # Vertical cut: H_cr = 3.83 c / gamma  ->  m = 0.261.
    res = ge.taylor_stability(0, c=25, gamma=18, H=5, beta=beta)
    assert res["m"] == pytest.approx(m, abs=0.001)
    assert res["FS"] == pytest.approx(25 / (m * 18 * 5), rel=0.01)


@pytest.mark.parametrize("phi", [0, 5, 12, 20, 28])
def test_taylor_steeper_is_never_safer(phi):
    FS = [ge.taylor_stability(phi, c=20, gamma=18, H=8, beta=b)["FS"]
          for b in range(max(15, phi + 1), 91)]
    assert all(a >= b for a, b in zip(FS[:-1], FS[1:]))


def test_taylor_friction_alone_holds_a_flat_slope():
    res = ge.taylor_stability(phi=30, c=5, gamma=18, H=5, beta=25)
    assert res["m"] == 0 and res["FS"] == float("inf")


# --- Sheet pile --------------------------------------------------------

@pytest.mark.parametrize("phi", [25, 30, 35, 40])
def test_sheet_pile_dry_sand_closed_form(phi):
    # Kp D^3 = Ka (H + D)^3  ->  D = H / ((Kp/Ka)^(1/3) - 1)
    kp = np.tan(np.radians(45 + phi / 2)) ** 2
    expected = 4 / (kp ** (2 / 3) - 1)
    res = ge.sheet_pile(gamma=18, H=4, phi=phi)
    assert res["D_theory"] == pytest.approx(expected, rel=1e-6)


def _toe_moment(D, H, phi, c, g, gs, zw, n=200_000):
    """Net moment about the toe by brute-force summation."""
    ka = np.tan(np.radians(45 - phi / 2)) ** 2
    kp = 1 / ka
    dz = (H + D) / n
    z = (np.arange(n) + 0.5) * dz
    zwf = max(zw, H)
    sv = np.where(z < zw, g * z, g * zw + gs * (z - zw))
    active = np.maximum(ka * sv - 2 * c * np.sqrt(ka), 0)
    active += 9.81 * np.maximum(z - zw, 0)
    svf = np.where(z < zwf, g * (z - H), g * (zwf - H) + gs * (z - zwf))
    passive = np.where(z > H, kp * svf + 2 * c * np.sqrt(kp), 0)
    passive += 9.81 * np.maximum(z - zwf, 0)
    return ((active - passive) * (H + D - z)).sum() * dz, (
        active * (H + D - z)).sum() * dz


@pytest.mark.parametrize("c, zw", [(0, 2), (0, 4), (0, 5), (8, 1), (12, 6)])
def test_sheet_pile_with_water_and_cohesion_balances(c, zw):
    D = ge.sheet_pile(gamma=19, H=4, phi=30, c=c, gamma_sub=10,
                      water_table=zw)["D_theory"]
    net, drive = _toe_moment(D, 4, 30, c, 19, 10, zw)
    assert D > 0
    assert abs(net) < 1e-3 * drive


def test_sheet_pile_inputs_have_an_effect():
    dry = ge.sheet_pile(18, 4, 30)["D_theory"]
    assert ge.sheet_pile(18, 4, 30, water_table=2)["D_theory"] > dry
    assert ge.sheet_pile(18, 4, 30, c=10)["D_theory"] < dry
    with pytest.raises(ValueError, match="water_table"):
        ge.sheet_pile(18, 4, 30, gamma_sub=9)


def test_sheet_pile_no_equilibrium_raises():
    # Undrained clay with 4c < gamma*H cannot hold the wall at any depth.
    with pytest.raises(ValueError, match="equilibrium"):
        ge.sheet_pile(gamma=18, H=4, phi=0, c=10)


# --- Lateral earth pressure ---------------------------------------------

def test_earth_pressure_acts_at_a_third_of_the_height():
    res = ge.earth_pressure(gamma=18, H=6, phi=30)
    assert res["h_point"] == pytest.approx(2.0)


def test_earth_pressure_surcharge_line_of_action():
    # 108 kN/m at 2 m + 20 kN/m at 3 m  ->  276/128 = 2.156 m
    res = ge.earth_pressure(gamma=18, H=6, phi=30, surcharge=10)
    assert res["P_total"] == pytest.approx(128.0)
    assert res["h_point"] == pytest.approx(276 / 128)


def test_earth_pressure_submerged_soil():
    # H = 6, water at 2 m, Ka = 1/3.  Pressures: 12 kPa at 2 m and
    # (36 + 4*(18 - 9.81))/3 = 22.92 kPa at the base.
    # P_soil = 12*2/2 + (12 + 22.92)/2*4 = 81.84;  P_water = 78.48
    res = ge.earth_pressure(gamma=18, H=6, phi=30, water_table=2)
    assert res["sigma_bot"] == pytest.approx(22.92)
    assert res["P_soil"] == pytest.approx(81.84)
    assert res["P_water"] == pytest.approx(78.48)
    # Moments about the base: 12*(4 + 2/3) + 48*2 + 21.84*4/3 + 78.48*4/3
    assert res["h_point"] == pytest.approx(285.76 / 160.32, rel=1e-4)


def test_earth_pressure_water_below_the_wall_changes_nothing():
    assert ge.earth_pressure(18, 6, 30, water_table=9) == \
        ge.earth_pressure(18, 6, 30)


def test_K0_alpan_uses_plasticity_index():
    # 0.19 + 0.233 * log10(20) = 0.493
    assert ge.K0(30, method="alpan", PI=20) == pytest.approx(0.493, abs=1e-3)
    with pytest.raises(ValueError, match="PI"):
        ge.K0(30, method="alpan")


# --- Bearing capacity ----------------------------------------------------

@pytest.mark.parametrize("method", ["terzaghi", "meyerhof", "hansen", "vesic"])
def test_bearing_water_table_equals_manual_submerged_weights(method):
    args = dict(c=5, Df=1.5, B=2, phi=30, L=3, method=method)
    sub = 20 - 9.81
    deep = ge.bearing_capacity(gamma=20, **args)["q_u"]
    base = ge.bearing_capacity(gamma=20, water_table="at_base", **args)["q_u"]
    above = ge.bearing_capacity(
        gamma=20, water_table="above_base", **args)["q_u"]
    assert base == pytest.approx(ge.bearing_capacity(
        gamma=sub, gamma_above=20, **args)["q_u"])
    assert above == pytest.approx(ge.bearing_capacity(gamma=sub, **args)["q_u"])
    assert above < base < deep


def test_bearing_water_table_bad_inputs():
    with pytest.raises(ValueError, match="water_table"):
        ge.bearing_capacity(0, 18, 1, 2, 30, water_table="nonsense")
    # An already-submerged weight would be reduced twice.
    with pytest.raises(ValueError, match="saturated"):
        ge.bearing_capacity(0, 8.7, 1, 2, 30, water_table="at_base")


def test_inclination_factor_stays_zero_beyond_phi():
    ig = [ge.bearing_inclination_factors(b, 30)["i_gamma"]
          for b in (0, 10, 30, 45, 60)]
    assert ig == pytest.approx([1, 4 / 9, 0, 0, 0])


# --- Settlement -----------------------------------------------------------

@pytest.mark.parametrize("shape, z_max", [("square", 4.0), ("strip", 8.0)])
def test_schmertmann_does_not_depend_on_layer_splitting(shape, z_max):
    one = ge.settlement_schmertmann(150, 2, 10000, shape=shape)["S"]
    for n in (2, 3, 50):
        e = np.linspace(0, z_max, n + 1)
        many = ge.settlement_schmertmann(
            150, 2, [10000] * n, layers=list(zip(e[:-1], e[1:])),
            shape=shape)["S"]
        assert many == pytest.approx(one, rel=1e-9)


def test_schmertmann_hand_calculation():
    # B = 2, Df = 0, q = 150: sigma_v at 1 m = 18, Iz_peak = 0.5 +
    # 0.1*sqrt(150/18) = 0.7887.  Area = (0.1 + 0.7887)/2*1 + 0.7887/2*3
    # = 1.6274 m.  C1 = 1, C2 = 1.2.  S = 1.2*150*1.6274/10000 = 29.3 mm
    S = ge.settlement_schmertmann(150, 2, 10000)["S"]
    assert S * 1000 == pytest.approx(29.29, abs=0.02)


def test_pile_settlement_vesic_hand_calculation():
    # s1 = (200 + 0.5*100)*10 / (0.0706858*25e6)  = 1.4147 mm
    # s2 = 200*0.03 / (0.3*6000)                  = 3.3333 mm
    # Cs = (0.93 + 0.16*sqrt(10/0.3))*0.03 = 0.055613
    # s3 = 100*0.055613 / (10*6000)               = 0.0927 mm
    res = ge.pile_settlement(300, 200, 100, D=0.3, L=10, Es=20000, qp_ult=6000)
    assert res["s1_elastic"] * 1000 == pytest.approx(1.4147, abs=1e-3)
    assert res["s2_tip"] * 1000 == pytest.approx(3.3333, abs=1e-3)
    assert res["s3_shaft"] * 1000 == pytest.approx(0.0927, abs=1e-3)


def test_pile_settlement_needs_qp_ult():
    with pytest.raises(ValueError, match="qp_ult"):
        ge.pile_settlement(300, 200, 100, D=0.3, L=10, Es=20000)


@pytest.mark.parametrize("shape, mm", [
    ("circle", 3.545),   # (1.2*sqrt(3.3333)      + 1.0) / 900 m
    ("square", 3.800),   # (1.2*sqrt(1.12*3.3333) + 1.1) / 900 m
    ("strip", 5.629),    # (1.2*sqrt(2.65*3.3333) + 1.5) / 900 m
])
def test_pmt_settlement_menard_hand_values(shape, mm):
    s = ge.pmt_settlement(q=150, B=2.0, Em=15000, shape=shape)
    assert s * 1000 == pytest.approx(mm, abs=0.002)


# --- Site and lab correlations ----------------------------------------------

@pytest.mark.parametrize("dcpi, cbr", [(5, 48.1), (10, 22.2), (25, 7.9)])
def test_dcp_cbr_webster_power_form(dcpi, cbr):
    # Usual form of the same equation: CBR = 292 / DCPI^1.12
    assert ge.dcp_cbr(dcpi, "webster") == pytest.approx(cbr, rel=0.01)


def test_nagaraj_uses_liquid_limit():
    # 0.2343 * 0.50 * 2.70 = 0.3163
    assert ge.compression_index("nagaraj", LL=50, Gs=2.7) == pytest.approx(
        0.3163, abs=1e-4)
    with pytest.raises(ValueError, match="LL"):
        ge.compression_index("nagaraj", e0=0.8, Gs=2.7)


def test_cpt_modulus_clay_uses_effective_stress():
    # Qt = (1000 - 200)/100 = 8  ->  M = 8 * 800 = 6400 kPa
    assert ge.cpt_modulus(1000, 200, Ic=3.0, sigma_v_eff=100) == \
        pytest.approx(6400)
    # Qt = 18 is capped at 14
    assert ge.cpt_modulus(2000, 200, Ic=3.0, sigma_v_eff=100) == \
        pytest.approx(14 * 1800)
    with pytest.raises(ValueError, match="sigma_v_eff"):
        ge.cpt_modulus(1000, 200, Ic=3.0)


def test_cpt_modulus_mixed_profile():
    M = ge.cpt_modulus(np.array([1000, 8000]), np.array([200, 200]),
                       Ic=np.array([3.0, 1.8]),
                       sigma_v_eff=np.array([100, 100]))
    assert M[0] == pytest.approx(6400)
    assert M[1] == pytest.approx(
        ge.cpt_modulus(8000, 200, Ic=1.8))


# --- USCS (ASTM D2487) --------------------------------------------------------

@pytest.mark.parametrize("LL, PL, symbol", [
    (40, 30, "ML"),      # PI 10, A-line 14.6: below
    (30, 26, "ML"),      # PI 4,  A-line 7.3: below
    (30, 28, "ML"),      # PI 2
    (20, 15, "CL-ML"),   # PI 5,  A-line 0: above
    (24, 17, "CL-ML"),   # PI 7,  the upper limit
    (24, 16, "CL"),      # PI 8
    (40, 20, "CL"),
])
def test_uscs_fine_grained_low_plasticity(LL, PL, symbol):
    res = ge.classify_uscs(LL=LL, PL=PL, sand=10, fines=90)
    assert res["symbol"] == symbol


@pytest.mark.parametrize("gravel, sand, symbol, name", [
    (10, 60, "SC-SM", "Silty, clayey sand"),
    (60, 10, "GC-GM", "Silty, clayey gravel"),
])
def test_uscs_silty_clayey_coarse_soils(gravel, sand, symbol, name):
    res = ge.classify_uscs(LL=20, PL=15, gravel=gravel, sand=sand, fines=30)
    assert res == {"symbol": symbol, "name": name}
