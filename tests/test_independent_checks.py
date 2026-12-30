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


@pytest.mark.filterwarnings("ignore:Terzaghi")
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
    res = ge.pile_settlement(300, 200, 100, D=0.3, L=10, Es=20000, qp_ult=6000,
                             Cp=0.03)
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
    s = ge.pmt_settlement(q=150, B=2.0, Em=15000, shape=shape, De=2.0)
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


# --- Footings: which side is B ------------------------------------------------


@pytest.mark.filterwarnings("ignore:Terzaghi")
@pytest.mark.parametrize("method", ["terzaghi", "meyerhof", "hansen", "vesic"])
@pytest.mark.parametrize("c, phi", [(0, 30), (20, 25), (50, 0)])
def test_bearing_capacity_does_not_depend_on_side_names(method, c, phi):
    a = ge.bearing_capacity(c, 18, 1, 4, phi, L=2, method=method)["q_u"]
    b = ge.bearing_capacity(c, 18, 1, 2, phi, L=4, method=method)["q_u"]
    assert a == pytest.approx(b)


# --- Earth pressure -----------------------------------------------------------

@pytest.mark.parametrize("H, phi, c, q", [
    (5, 30, 20, 0), (6, 25, 15, 0), (6, 25, 15, 10), (8, 0, 25, 0),
])
def test_active_pressure_has_no_tension(H, phi, c, q):
    gamma, K = 18.0, np.tan(np.radians(45 - phi / 2)) ** 2

    def p(z):
        return max(0.0, K * (q + gamma * z) - 2 * c * np.sqrt(K))

    z0 = min(max((2 * c / np.sqrt(K) - q) / gamma, 0), H)  # tension depth
    P = quad(p, z0, H)[0]
    M = quad(lambda z: p(z) * (H - z), z0, H)[0]
    res = ge.earth_pressure(gamma, H, phi, c=c, surcharge=q)
    assert res["P_total"] == pytest.approx(P)
    assert res["h_point"] == pytest.approx(M / P)
    assert res["sigma_top"] >= 0


def test_active_pressure_of_a_soil_that_stands_alone_is_zero():
    # Critical height 4c/gamma = 11 m; tension depth 5.6 m > H
    res = ge.earth_pressure(18, 5, 0, c=50)
    assert res["P_total"] == 0


def _trial_wedge(phi, delta, alpha):
    """Largest wall force / (gamma H^2 / 2) over all plane wedges.

    ``alpha`` positive: the top of the wall leans away from the backfill,
    so the soil rests on the face. The wall is on the left.
    """
    phi, delta, alpha = np.radians([phi, delta, alpha])
    rho = np.radians(np.linspace(1, 89, 200001))  # failure plane, horizontal
    W = 1 / np.tan(rho) + np.tan(alpha)  # weight / (gamma H^2 / 2)
    # Force triangle of W, P (wall) and R (failure plane).
    P = W * np.sin(rho - phi) / np.cos(rho - phi - alpha - delta)
    return P[W > 0].max()


@pytest.mark.parametrize("alpha", [-10, 0, 10, 20])
def test_coulomb_ka_wall_inclination_sign(alpha):
    assert ge.Ka(30, delta=20, alpha=alpha, method="coulomb") == \
        pytest.approx(_trial_wedge(30, 20, alpha), rel=1e-4)


def test_rankine_rejects_wall_friction_and_inclination():
    for f in (ge.Ka, ge.Kp):
        with pytest.raises(ValueError, match="coulomb"):
            f(30, delta=20)
        with pytest.raises(ValueError, match="coulomb"):
            f(30, alpha=10)


@pytest.mark.parametrize("M", [100, 250, 390])
def test_wall_bearing_pressure_balances_the_load(M):
    V, B = 400.0, 2.0
    res = ge.wall_bearing(V, M, B)
    if res["within_kern"]:
        force = (res["q_max"] + res["q_min"]) / 2 * B
        moment = (res["q_max"] - res["q_min"]) * B ** 2 / 12
    else:
        contact = 2 * V / res["q_max"]
        force = V
        moment = V * (B / 2 - contact / 3)
        assert contact < B
    assert force == pytest.approx(V)
    assert moment == pytest.approx(M)


@pytest.mark.parametrize("M", [400, 600])
def test_wall_bearing_resultant_outside_the_base(M):
    with pytest.raises(ValueError, match="overturns"):
        ge.wall_bearing(400, M, 2, q_ult=600)


# --- Settlement ---------------------------------------------------------------

@pytest.mark.parametrize("sigma_pc, mm", [
    # by hand: 3/1.92 * (0.05 log(100/80) + 0.27 log(160/100)) = 93.68 mm
    (100, 93.68),
    # 3/1.92 * 0.05 * log(160/80) = 23.52 mm
    (200, 23.52),
])
@pytest.mark.parametrize("kind", ["OC", "oc", "auto"])
def test_oc_settlement_past_preconsolidation(sigma_pc, mm, kind):
    S = ge.settlement_primary(Cc=0.27, Cr=0.05, e0=0.92, H=3, sigma0=80,
                              delta_sigma=80, sigma_pc=sigma_pc, kind=kind)
    assert S * 1000 == pytest.approx(mm, abs=0.01)


def test_oc_settlement_explicit_regimes():
    args = dict(Cc=0.27, Cr=0.05, e0=0.92, H=3, sigma0=80, delta_sigma=80)
    S = ge.settlement_primary(**args, sigma_pc=100, kind="OC_cross")
    assert S * 1000 == pytest.approx(93.68, abs=0.01)
    S = ge.settlement_primary(**args, sigma_pc=200, kind="OC_below")
    assert S * 1000 == pytest.approx(23.52, abs=0.01)
    with pytest.raises(ValueError, match="does not fit"):
        ge.settlement_primary(**args, sigma_pc=100, kind="OC_below")
    with pytest.raises(ValueError, match="does not fit"):
        ge.settlement_primary(**args, sigma_pc=200, kind="OC_cross")
    with pytest.raises(ValueError, match="sigma_pc"):
        ge.settlement_primary(**args, sigma_pc=60, kind="OC")


@pytest.mark.parametrize("L", [1, 2, 5, 10])
def test_flexible_rectangle_settlement(L):
    # Boussinesq: w = q (1 - mu^2) / (pi E) * integral of dA / r. In polar
    # coordinates from a corner the integral is that of the ray lengths.
    def corner(b, l):
        t = np.arctan2(l, b)
        return (quad(lambda a: b / np.cos(a), 0, t)[0]
                + quad(lambda a: l / np.sin(a), t, np.pi / 2)[0])

    w_corner = 200 * (1 - 0.3 ** 2) / (np.pi * 10000) * corner(1, L)
    w_centre = 200 * (1 - 0.3 ** 2) / (np.pi * 10000) * 4 * corner(0.5, L / 2)
    for sides in (dict(B=1, L=L), dict(B=L, L=1)):
        assert ge.settlement_immediate(
            200, Es=10000, shape="flexible_corner", **sides) == \
            pytest.approx(w_corner)
        assert ge.settlement_immediate(
            200, Es=10000, shape="flexible_centre", **sides) == \
            pytest.approx(w_centre)


def test_immediate_settlement_rejects_inputs_it_cannot_use():
    with pytest.raises(ValueError, match="mu"):
        ge.settlement_immediate(200, 2, 10000, mu=0.7)
    with pytest.raises(ValueError, match="flexible"):
        ge.settlement_immediate(200, 2, 10000, shape="rigid_square", L=4)
    with pytest.raises(ValueError, match="flexible"):
        ge.settlement_immediate(200, 2, 10000, Ip=1.5, L=4)


@pytest.mark.parametrize("layers", [
    [(0, 2)], [(0, 2), (3, 4)], [(0, 2), (1, 4)], [(1, 4)], [(2, 4), (0, 2)],
])
def test_schmertmann_layers_must_cover_the_influence_depth(layers):
    with pytest.raises(ValueError, match="layers"):
        ge.settlement_schmertmann(150, 2, [1e4] * len(layers), layers, Df=1)


# --- Consolidation test -------------------------------------------------------

LOADS = [50, 100, 200, 400, 800, 1600]
VOIDS = [1.00, 0.98, 0.93, 0.80, 0.66, 0.52]


@pytest.mark.parametrize("stress, e, Cr", [
    # unloading at the end: 0.04 / log(1600/300)
    (LOADS + [300], VOIDS + [0.56], 0.04 / np.log10(1600 / 300)),
    # unload-reload loop from 400 to 100: 0.03 / log(4)
    ([50, 100, 200, 400, 200, 100, 200, 400, 800, 1600],
     [1.00, 0.98, 0.93, 0.80, 0.815, 0.83, 0.82, 0.795, 0.66, 0.52],
     0.03 / np.log10(4)),
])
def test_unloading_does_not_disturb_the_virgin_line(stress, e, Cr):
    res = ge.oedometer(stress, e)
    assert res["Cc"] == pytest.approx(0.14 / np.log10(2))
    assert res["Cr"] == pytest.approx(Cr)
    assert ge.preconsolidation(stress, e)["pc"] == pytest.approx(
        ge.preconsolidation(LOADS, VOIDS)["pc"])


def _hyperbolic_curve(x, corner, width):
    """Two straight limbs (slopes 0.04 and 0.40) joined by a hyperbola."""
    u = x - np.log10(corner)
    return 1.0 - 0.04 * x - 0.18 * (u + np.sqrt(u ** 2 + width ** 2))


@pytest.mark.parametrize("corner", [80, 110, 150, 200])
@pytest.mark.parametrize("width", [0.1, 0.2, 0.3])
def test_preconsolidation_follows_casagrande(corner, width):
    # Casagrande's construction on the continuous curve, by finite
    # differences; the function only sees eight readings of it.
    s = np.array([12.5, 25, 50, 100, 200, 400, 800, 1600])
    x = np.linspace(np.log10(s[0]), np.log10(s[-1]), 20001)
    y = _hyperbolic_curve(x, corner, width)
    d1 = np.gradient(y, x)
    d2 = np.gradient(d1, x)
    i = np.argmax((-d2 / (1 + d1 ** 2) ** 1.5)[5:-5]) + 5
    m, b = d1[-10], y[-10] - d1[-10] * x[-10]
    pc = 10 ** ((y[i] - d1[i] / 2 * x[i] - b) / (m - d1[i] / 2))
    e = _hyperbolic_curve(np.log10(s), corner, width)
    assert ge.preconsolidation(s, e)["pc"] == pytest.approx(pc, rel=0.05)


def test_preconsolidation_needs_a_bend():
    with pytest.raises(ValueError, match="bend"):
        ge.preconsolidation([50, 100, 200, 400], [1.0, 0.9, 0.8, 0.7])


def _terzaghi_U(T):
    M = np.pi / 2 * (2 * np.arange(500) + 1)
    return 1 - np.sum(2 / M ** 2 * np.exp(-np.outer(T, M ** 2)), axis=1)


@pytest.mark.parametrize("method, tol", [("log", 0.03), ("root", 0.05)])
@pytest.mark.parametrize("true_cv", [0.01, 0.05, 0.2])
@pytest.mark.parametrize("creep", [0.0, 0.08])
@pytest.mark.parametrize("seating", [0.0, 0.1])
def test_cv_recovers_the_theory(method, tol, true_cv, creep, seating):
    # Readings made from Terzaghi's series, with secondary compression and a
    # jump at the start that is not consolidation.
    t = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240, 480, 1440])
    T = true_cv * t
    d = seating + _terzaghi_U(T) + creep * np.log10(1 + T)
    res = ge.cv(np.r_[0, t], np.r_[0, d], method=method, H_dr=1.0)
    assert res["cv"] == pytest.approx(true_cv, rel=tol)
    assert res["d0"] == pytest.approx(seating, abs=0.02)


def test_cv_rejects_readings_that_stop_too_early():
    t = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8])
    d = _terzaghi_U(0.05 * t)
    with pytest.raises(ValueError, match="flattens"):
        ge.cv(t, d, method="log")
    with pytest.raises(ValueError, match="90 %"):
        ge.cv(t, d, method="root")


def test_cv_plot_accepts_upper_case():
    import matplotlib.pyplot as plt
    t = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240])
    assert ge.cv_plot(t, _terzaghi_U(0.05 * t), method="LOG")["cv"] == \
        pytest.approx(0.05, rel=0.03)
    plt.close("all")


# --- Strength tests -----------------------------------------------------------

def test_strength_line_with_negative_cohesion_is_refitted():
    # Best line through the origin: tan(phi) = sum(s t) / sum(s^2) = 20/35
    res = ge.direct_shear([50, 100, 150], [20, 55, 90])
    assert res["c"] == 0
    assert res["phi"] == pytest.approx(np.degrees(np.arctan(20 / 35)))
    # Same check by brute force on q = p sin(phi)
    s3, ds = np.array([50, 100, 200]), np.array([80, 200, 440])
    p, q = s3 + ds / 2, ds / 2
    phi = np.linspace(20, 45, 25001)
    miss = ((q - np.outer(np.sin(np.radians(phi)), p)) ** 2).sum(axis=1)
    for res in (ge.triaxial(s3, ds), ge.mohr_circle(s3 + ds, s3)):
        assert res["c"] == 0
        assert res["phi"] == pytest.approx(phi[miss.argmin()], abs=0.002)


def test_strength_that_falls_with_stress_raises():
    with pytest.raises(ValueError, match="negative friction"):
        ge.direct_shear([50, 100, 150], [90, 55, 20])
    with pytest.raises(ValueError, match="negative friction"):
        ge.triaxial([50, 100, 200], [200, 150, 90])


# --- Permeability, compaction, phase relations --------------------------------

def test_permeability_plot_recovers_k():
    import matplotlib.pyplot as plt
    k, A, a, L = 0.02, 30.0, 1.5, 12.0
    i = np.array([0.5, 1.0, 2.0])
    assert ge.permeability_plot(k * i * A, i, A=A)["k"] == pytest.approx(k)
    t = np.array([0, 60, 120, 240])
    h = 100 * np.exp(-k * A * t / (a * L))  # solution of a dh/dt = -k A h / L
    falling = dict(time_values=t, head_values=h, test_type="falling")
    assert ge.permeability_plot(**falling, a=a, L=L, A=A)["k"] == \
        pytest.approx(k)
    # Without the specimen size there is a slope but no k
    assert ge.permeability_plot(**falling)["k"] is None
    with pytest.raises(ValueError, match="a, L and A"):
        ge.permeability_plot(**falling, A=A)
    plt.close("all")


@pytest.mark.parametrize("gd", [
    [16, 16.8, 17.55, 18.25],    # still rising at the last point
    [18.25, 17.55, 16.8, 16],    # falling from the first point
    [18, 17, 17, 18],            # a valley
])
def test_proctor_needs_a_peak_inside_the_data(gd):
    with pytest.raises(ValueError, match="no peak"):
        ge.proctor([8, 10, 12, 14], gd)


def test_density_from_mass_and_volume_is_bulk_only():
    assert ge.density(mass=200, volume=0.1) == pytest.approx(19.62, abs=0.01)
    for kind in ("dry", "saturated", "submerged", "typo"):
        with pytest.raises(ValueError, match="kind"):
            ge.density(mass=200, volume=0.1, kind=kind)


# --- Pile load tests ----------------------------------------------------------

def test_hansen_80_recovers_its_own_criterion():
    # Hansen's curve peaks at Qu, and carries 0.8 Qu at a quarter of the
    # settlement: Q = Qu * 2 sqrt(x) / (1 + x) with x = s / su.
    s = np.linspace(2, 20, 10)
    x = s / 20.0
    Q = 1000 * 2 * np.sqrt(x) / (1 + x)
    assert np.interp(5, s, Q) == pytest.approx(800, rel=0.01)
    res = ge.hansen_80(Q, s)
    assert res["Qu_hansen"] == pytest.approx(1000)
    assert res["settlement_at_failure"] == pytest.approx(20)


def test_davisson_with_a_falling_load_after_the_peak():
    res = ge.davisson([0, 500, 1000, 1500, 1400, 1300], [0, 1, 2, 4, 15, 40],
                      diameter=300, length=12000, area=70686,
                      elastic_modulus=30)
    Q, s = res["Qu_davisson"], res["settlement_at_failure"]
    # The point lies on the offset line and on the measured 1500-1400 branch
    assert s == pytest.approx(Q * 12000 / (70686 * 30) + 3.81 + 300 / 120)
    assert Q == pytest.approx(1500 - 100 * (s - 4) / 11)


def test_fhwa_criterion_must_be_covered_by_the_readings():
    assert np.isnan(ge.fhwa_5_percent([1000, 1500], [40, 60], 600)["Qu_fhwa"])
    # First time at 30 mm, with unloading afterwards: halfway 1500-1600
    Q = [0, 1000, 1500, 1600, 800, 0]
    s = [0, 10, 20, 40, 36, 25]
    assert ge.fhwa_5_percent(Q, s, 600)["Qu_fhwa"] == pytest.approx(1550)


# --- Lefranc test -------------------------------------------------------------

@pytest.mark.parametrize("L, D, H", [(0.5, 0.076, 2.0), (2.0, 0.1, 0.5)])
def test_lefranc_matches_a_line_source(L, D, H):
    # Point sources spread evenly over the cavity axis, each giving a head
    # q / (4 pi k r); the head on the cavity wall at mid-height is H.
    k = 3e-6
    integral = quad(lambda z: 1 / np.hypot(z, D / 2), -L / 2, L / 2,
                    points=[0])[0]
    Q = 4 * np.pi * k * H * L / integral
    assert ge.lefranc_test(Q, H, D, L) == pytest.approx(k)


def test_lefranc_rejects_other_methods():
    with pytest.raises(ValueError, match="constant_head"):
        ge.lefranc_test(1e-5, 2, 0.076, 0.5, method="falling_head")


# --- Liquefaction chart -------------------------------------------------------

@pytest.mark.parametrize("Mw", [6.0, 7.5, 8.5])
def test_liquefaction_chart_shades_where_the_factor_of_safety_is_low(Mw):
    import matplotlib.pyplot as plt
    ax = ge.liquefaction_chart(Mw=Mw, methods=["youd_2001"]).axes[0]
    zone = ax.collections[0].get_paths()[0]
    CRR = ge.liquefaction_crr(N160cs=15, method="youd_2001")["CRR"]
    for CSR in (0.05, 0.10, 0.14, 0.18, 0.25, 0.35, 0.55):
        FS = ge.liquefaction_fos(CSR=CSR, CRR=CRR, Mw=Mw)["FS"]
        assert zone.contains_point((15, CSR)) == (FS < 1)
    plt.close("all")


# --- Piles --------------------------------------------------------------------

@pytest.mark.parametrize("phi, Nq", [(20, 12.4), (30, 56.7), (35, 143),
                                     (40, 346), (45, 930)])
def test_meyerhof_pile_factor_and_its_limit(phi, Nq):
    # The limit 0.5 pa Nq* tan(phi) is reached at sigma'_v = 0.5 pa tan(phi)
    at_limit = 50 * np.tan(np.radians(phi))
    shallow = ge.pile_end_bearing(phi=phi, sigma_v_eff=at_limit / 2)
    deep = ge.pile_end_bearing(phi=phi, sigma_v_eff=10 * at_limit)
    assert shallow["q_p"] == pytest.approx(Nq * at_limit / 2)
    assert deep["q_p"] == pytest.approx(Nq * at_limit)


def test_meyerhof_pile_factor_outside_the_table():
    with pytest.raises(ValueError, match="20 to 45"):
        ge.pile_end_bearing(phi=48, sigma_v_eff=100)


@pytest.mark.parametrize("Su, sv", [(25, 100), (60, 60), (25, 20), (200, 80)])
def test_api_alpha_in_its_other_form(Su, sv):
    # f = 0.5 sqrt(Su sv) or 0.5 Su^0.75 sv^0.25, whichever is larger, <= Su
    f = min(Su, max(0.5 * (Su * sv) ** 0.5, 0.5 * Su ** 0.75 * sv ** 0.25))
    assert ge.pile_skin_friction(Su=Su, sigma_v_eff=sv)["f_s"] == (
        pytest.approx(f))


@pytest.mark.parametrize("L, lam", [(10, 0.245), (20, 0.173), (30, 0.136),
                                    (12.5, 0.2225), (90, 0.110)])
def test_lambda_falls_with_the_pile_length(L, lam):
    f = ge.pile_skin_friction(Su=40, sigma_v_eff=90, method="lambda", L=L)
    assert f["f_s"] == pytest.approx(lam * 170)


def test_lambda_layers_are_averaged_by_thickness():
    layered = ge.pile_skin_friction(
        Su=[20, 60], sigma_v_eff=[30, 110], method="lambda",
        layer_thicknesses=[5, 15])
    assert layered["f_s"] == pytest.approx(0.173 * (90 + 2 * 50))
    with pytest.raises(ValueError, match="length"):
        ge.pile_skin_friction(Su=50, sigma_v_eff=100, method="lambda")
    with pytest.raises(ValueError, match="layer_thicknesses"):
        ge.pile_skin_friction(Su=50, sigma_v_eff=100, layer_thicknesses=[1])


@pytest.mark.parametrize("P, e", [(30, 0.4), (120, 0.25), (50, 0.0)])
def test_hiley_keeps_the_energy_left_after_the_impact(P, e):
    # Two bodies collide: momentum is kept, the speeds separate with e.
    W, v = 50.0, 5.0
    v_pile = (1 + e) * W * v / (W + P)
    v_hammer = v_pile - e * v
    assert W * v_hammer + P * v_pile == pytest.approx(W * v)
    left = (W * v_hammer ** 2 + P * v_pile ** 2) / (W * v ** 2)
    res = ge.hiley(W, 1.5, 0.85, 0.010, 0.005, pile_weight=P, restitution=e)
    # Work: set, plus half the elastic compression
    assert res["Qu_hiley"] * 0.0125 == pytest.approx(W * 1.5 * 0.85 * left)


def test_hiley_needs_the_pile_weight():
    with pytest.raises(ValueError, match="pile_weight"):
        ge.hiley(50, 1.5, 0.85, 0.010, 0.005)


@pytest.mark.parametrize("ratio", [1.0, 0.85, 0.5, 0.2])
def test_beta_is_the_impedance_ratio(ratio):
    # Reflection of a wave where the impedance changes from 1 to ratio
    Fu = 2000 * (ratio - 1) / (ratio + 1)
    res = ge.beta_integrity(force_down=2000, force_up=Fu)
    assert res["beta"] == pytest.approx(ratio)


def test_beta_of_a_sound_pile_with_shaft_resistance():
    # A shaft resistance R sends R/2 back up; that is no damage.
    res = ge.beta_integrity(force_down=2000, force_up=200,
                            shaft_resistance=400)
    assert res["beta"] == pytest.approx(1.0)


# --- At-rest pressure and SPT -------------------------------------------------

def test_K0_does_not_ignore_the_overconsolidation_ratio():
    assert ge.K0(30, OCR=4, method="mayne") == pytest.approx(1.0)
    assert ge.K0(30) == pytest.approx(0.5)
    for kwargs in ({"OCR": 4}, {"OCR": 4, "method": "alpan", "PI": 20},
                   {"OCR": 0.5, "method": "mayne"}):
        with pytest.raises(ValueError, match="OCR"):
            ge.K0(30, **kwargs)


def test_stroud_factor_falls_with_plasticity():
    f1 = [ge.spt_su(1, PI=PI) for PI in (15, 20, 25, 30, 40, 60)]
    assert all(a >= b for a, b in zip(f1, f1[1:]))
    # Stroud's own summary: over 6 kPa at low, 4 to 5 kPa for 35 < PI < 65
    assert f1[0] > 6
    assert 4 <= f1[-1] <= f1[-2] <= 5
    with pytest.raises(ValueError):
        ge.spt_su(10, PI=5)


def test_kulhawy_mayne_needs_the_stress():
    # (20 / (12.2 + 20.3 * 0.25))^0.34 = 1.0511, arctan = 46.4 degrees
    assert ge.spt_friction_angle(20, 25, method="kulhawy") == pytest.approx(
        46.4, abs=0.05)
    with pytest.raises(ValueError, match="sigma_v"):
        ge.spt_friction_angle(20, method="kulhawy")


def test_hatanaka_energy_conversion():
    # Written as sqrt(20 N1) + 20 for blow counts at 78 % energy
    N78 = np.array([5, 10, 20])
    N60 = N78 * 78 / 60
    np.testing.assert_allclose(ge.spt_friction_angle(N60),
                               np.sqrt(20 * N78) + 20, atol=0.03)


@pytest.mark.parametrize("N, phi", [(4, 28), (10, 30), (30, 36), (50, 41)])
def test_peck_friction_angle_table(N, phi):
    assert ge.spt_friction_angle(N, method="peck") == pytest.approx(
        phi, abs=0.5)


def test_overburden_factor_near_the_surface():
    for method in ("liao_whitman", "peck"):
        assert ge.spt_n160(10, 10, method=method) == pytest.approx(17)


# --- Pressuremeter ------------------------------------------------------------

def _menard_curve(p0=100, pf=600, v1=150, v2=230, pL=1000, V0=535,
                  v_end=700):
    """Contact phase, straight elastic phase, then p linear in 1/v."""
    p = [0, p0 / 2] + list(np.linspace(p0, pf, 6))
    v = [0, 0.8 * v1] + list(np.linspace(v1, v2, 6))
    plastic = np.linspace(v2, v_end, 8)[1:]
    inv = (1 / v2 - 1 / plastic) / (1 / v2 - 1 / (V0 + 2 * v1))
    return np.append(p, pf + (pL - pf) * inv), np.append(v, plastic)


@pytest.mark.parametrize("v_end", [700, 900])  # below and beyond 835 cm3
def test_pmt_parameters_recovers_a_known_curve(v_end):
    p, v = _menard_curve(v_end=v_end)
    res = ge.pmt_parameters(p, v)
    assert (res["p0"], res["pf"]) == pytest.approx((100, 600))
    # E = 2 (1 + 0.33) (535 + 190) * 500 / 80
    assert res["Em"] == pytest.approx(12053, abs=1)
    assert res["pL"] == pytest.approx(1000, rel=0.01)
    assert res["pL_extrapolated"] == (v_end < 835)


def test_pmt_parameters_options():
    p, v = _menard_curve()
    own = ge.pmt_parameters(p, v, elastic_range=(200, 500))
    assert (own["p0"], own["pf"]) == (200, 500)
    assert own["Em"] == pytest.approx(12053, abs=1)
    assert ge.pmt_parameters(p, v, V0=790)["Em"] == pytest.approx(
        2.66 * 980 * 500 / 80)
    with pytest.raises(ValueError, match="increase"):
        ge.pmt_parameters([0, 50, 100, 60, 150, 200], [0, 10, 20, 18, 30, 40])
    # Stopped inside the elastic phase: no limit pressure
    assert np.isnan(ge.pmt_parameters(p[:8], v[:8])["pL"])


@pytest.mark.parametrize("kwargs, k", [
    (dict(soil="clay"), 0.8),                                   # surface
    (dict(soil="clay", shape="square", De=2, B=2), 1.0),        # 0.8 * 1.25
    (dict(soil="clay", shape="strip", De=2, B=2), 0.92),        # 0.8 * 1.15
    (dict(soil="sand", category="C", shape="square", De=2, B=2), 1.8),
    (dict(soil="gravel", category="B", shape="rectangle", De=1, B=2, L=4),
     1.2),                                                      # 1 + .5*.8*.5
    (dict(soil="chalk", category="B", shape="strip"), 1.3),
])
def test_pmt_bearing_factor_by_hand(kwargs, k):
    res = ge.pmt_bearing(pL=1100, p0=100, sigma_v=40, **kwargs)
    assert res["k"] == pytest.approx(k)
    assert res["qu"] == pytest.approx(40 + 1000 * k)


def test_pmt_bearing_category_from_the_limit_pressure():
    found = [ge.pmt_bearing(pL, 50, 20, soil="clay")["category"]
             for pL in (500, 1500, 2200, 2600)]
    assert found == ["A", "B", "B", "C"]
    for bad in ({}, {"soil": "clay", "De": 1}, {"soil": "clay", "p0": 900}):
        with pytest.raises(ValueError):
            ge.pmt_bearing(**{"pL": 800, "p0": 100, "sigma_v": 50, **bad})


def test_pmt_su_ratio_grows_with_strength():
    # FHWA: pL*/su about 5.5 below 50 kPa and about 10 near 150 kPa
    assert 5 < 250 / ge.pmt_su(250, 0) < 6.5
    assert 9 < 1500 / ge.pmt_su(1500, 0) < 10


def test_pmt_settlement_of_shallow_footings():
    deep, half, surface = (
        ge.pmt_settlement(150, 2.0, 15000, De=De) for De in (2.0, 1.0, 0))
    assert half / deep == pytest.approx(1.1)
    assert surface / deep == pytest.approx(1.2)
    assert ge.pmt_settlement(150, 2.0, 15000, De=9) == pytest.approx(deep)


# --- Damping ------------------------------------------------------------------

def _masing_damping(x, a):
    """Damping (%) of the Masing loop of tau = x / (1 + x^a), integrated."""
    def tau(g):
        return g / (1 + g ** a)
    area = 8 * (quad(tau, 0, x)[0] - x * tau(x) / 2)
    return 100 * area / (4 * np.pi * x * tau(x) / 2)


@pytest.mark.parametrize("strain", [1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
@pytest.mark.parametrize("PI, sigma", [(0, 100), (50, 400)])
def test_darendeli_damping_against_the_loop_area(strain, PI, sigma):
    s = sigma / 101.325
    gamma_r = s ** 0.3483 * (0.0352 + 0.0010 * PI) / 100
    G = 1 / (1 + (strain / gamma_r) ** 0.919)
    D_min = s ** -0.2889 * (0.8005 + 0.0129 * PI)
    b = 0.6329 - 0.0057 * np.log(10)
    D = b * G ** 0.1 * _masing_damping(strain / gamma_r, 0.919) + D_min
    # Darendeli replaces the integral by a cubic fit, good to 0.3 % damping
    assert ge.damping_ratio(strain, sigma, PI) * 100 == pytest.approx(
        D, abs=0.3)


def test_darendeli_damping_at_its_limits():
    small = ge.damping_ratio(0, 100, 0)
    assert small == pytest.approx(0.00804, abs=1e-5)
    assert ge.damping_ratio(1e-12, 100, 0) == pytest.approx(small)
    with pytest.raises(ValueError, match="cycles"):
        ge.damping_ratio(1e-4, N_cycles=0)
    with pytest.raises(ValueError, match="Hz"):
        ge.damping_ratio(1e-4, freq_Hz=0.01)


@pytest.mark.parametrize("strain, PI, G, D", [
    (1e-3, 0, 0.26, 0.150), (1e-4, 15, 0.81, 0.045), (1e-3, 50, 0.67, 0.062),
    (1e-2, 200, 0.53, 0.081), (1e-4, 40, 0.925, 0.0335),
])
def test_vucetic_dobry_chart(strain, PI, G, D):
    vd = {"PI": PI, "method": "vucetic_dobry"}
    assert ge.modulus_reduction(strain, **vd) == pytest.approx(G)
    assert ge.damping_ratio(strain, **vd) == pytest.approx(D)
    with pytest.raises(ValueError):
        ge.damping_ratio(0.05, **vd)


# --- CPT files ----------------------------------------------------------------

GEF = """#GEFID= 1, 1, 0
#COLUMN= 4
#COLUMNINFO= 1, m, Sondeertrajectlengte, 1
#COLUMNINFO= 2, MPa, Conusweerstand, 2
#COLUMNINFO= 3, MPa, Plaatselijke wrijving, 3
#COLUMNINFO= 4, MPa, Waterspanning, 6
#COLUMNVOID= 1, -1
#COLUMNVOID= 3, 0
#COLUMNSEPARATOR= ;
#RECORDSEPARATOR= !
#EOH=
1.00;2.5;0.02;0;!
1.02;3.0;0;0.01;!
"""


def test_gef_columns_are_found_by_quantity_number(tmp_path):
    path = tmp_path / "s.gef"
    path.write_text(GEF)
    c = ge.CPT.from_gef(path)
    np.testing.assert_allclose(c.depth, [1.00, 1.02])
    np.testing.assert_allclose(c.qc, [2500, 3000])
    np.testing.assert_allclose(c.fs, [20, np.nan])  # void of column 3 only
    np.testing.assert_allclose(c.u2, [0, 10])


@pytest.mark.parametrize("old, new, message", [
    ("3.0;0;", "3,0;0;", "cannot read"),
    ("1.02;3.0;0;0.01;!", "1.02;3.0!", "cannot read"),
    ("Conusweerstand, 2", "Conusweerstand, 9", "quantity number"),
    ("2, MPa", "2, tsf", "Unknown unit"),
])
def test_gef_problems_are_reported(tmp_path, old, new, message):
    path = tmp_path / "s.gef"
    path.write_text(GEF.replace(old, new))
    with pytest.raises(ValueError, match=message):
        ge.CPT.from_gef(path)


AGS = """"GROUP","SCPT"
"HEADING","LOCA_ID","SCPG_TESN","SCPT_DPTH","SCPT_RES","SCPT_FRES","SCPT_PWP2"
"UNIT","","","m","MPa","MPa","kPa"
"TYPE","ID","X","2DP","2DP","3DP","1DP"
"DATA","CPT1","01","1.00","2.50","0.020","15"
"DATA","CPT1","01","1.02","3.00","","16"
"DATA","CPT2","01","1.00","9.00","0.090","17"
"""


def test_ags_sounding_with_units(tmp_path):
    path = tmp_path / "s.ags"
    path.write_text(AGS, encoding="utf-8-sig")
    c = ge.CPT.from_ags(path, loca_id="CPT1")
    np.testing.assert_allclose(c.qc, [2500, 3000])
    np.testing.assert_allclose(c.fs, [20, np.nan])
    np.testing.assert_allclose(c.u2, [15, 16])
    with pytest.raises(ValueError, match="2 soundings"):
        ge.CPT.from_ags(path)


# --- Classification and grading -----------------------------------------------

@pytest.mark.parametrize("kwargs, group, GI", [
    # Limits of AASHTO M145: No. 10 / No. 40 / No. 200 passing
    (dict(LL=0, PL=0, gravel=50, sand=35, fines=15, passing_40=30), "A-1-a", 0),
    (dict(LL=0, PL=0, gravel=45, sand=40, fines=15, passing_40=30), "A-1-b", 0),
    (dict(LL=20, PL=15, gravel=30, sand=45, fines=25, passing_40=50), "A-1-b", 0),
    (dict(LL=0, PL=0, gravel=5, sand=85, fines=10, passing_40=51), "A-3", 0),
    (dict(LL=0, PL=0, gravel=5, sand=80, fines=15, passing_40=60), "A-2-4", 0),
    # Group index worked by hand
    (dict(LL=25, PL=24, fines=60), "A-4", 0),       # 3.125 - 4.05 < 0
    (dict(LL=30, PL=25, fines=80), "A-4", 4),       # 6.75 - 3.25 = 3.5
    (dict(LL=50, PL=20, fines=30), "A-2-7", 3),     # second part only
    (dict(LL=45, PL=35, fines=30), "A-2-5", 0),
])
def test_aashto_groups(kwargs, group, GI):
    res = ge.classify_aashto(**kwargs)
    assert (res["group"], res["group_index"]) == (group, GI)


def test_aashto_asks_for_the_no_40_sieve():
    with pytest.raises(ValueError, match="passing_40"):
        ge.classify_aashto(LL=0, PL=0, gravel=5, sand=90, fines=5)
    # At most 25 % passes No. 10, so it can only be A-1-a
    assert ge.classify_aashto(LL=0, PL=0, gravel=75, sand=20,
                              fines=5)["group"] == "A-1-a"


def test_combined_curve_refers_to_the_whole_sample():
    sieve = {"opening": [4.75, 0.425, 0.075], "percent_finer": [90, 40, 10]}
    hydro = ge.hydro_ana([30, 20, 10], [1, 10, 100], 20, Ws=50)
    both = ge.process_combined_data(sieve, hydro)
    # 60, 40, 20 % of the 10 % that passed the No. 200 sieve
    np.testing.assert_allclose(both["percent_finer"], [90, 40, 10, 6, 4, 2])
    assert np.all(np.diff(both["diameter"]) < 0)
    with pytest.raises(ValueError, match="split"):
        ge.process_combined_data(sieve, hydro, split=2.0)


def test_hydrometer_temperature_correction():
    # 47 - 6 + 1.3 = 42.3 at 25 C; whole-number readings with 22.5 C
    assert ge.hydro_ana([47], [2], 25, Cz=6)["Rc"][0] == pytest.approx(42.3)
    assert ge.hydro_ana([30], [2], 22.5)["Rc"][0] == pytest.approx(30.55)
    with pytest.raises(ValueError, match="15 and 30"):
        ge.hydro_ana([30], [2], 35)


# --- CBR and compression index ------------------------------------------------

@pytest.mark.parametrize("cbr", [ge.cbr_test, ge.field_cbr_test])
def test_cbr_zero_correction(cbr):
    # A good curve pushed 0.7 mm to the right by a loose start
    pen = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    load = np.array([0, 2, 4, 5.5, 6.8, 7.9, 8.8, 9.5])
    clean = cbr(pen, load)
    moved = cbr(np.append(0, pen + 0.7)[[0, 2, 3, 4, 5, 6, 7, 8]], load)
    assert clean["zero_offset"] == 0
    assert moved["zero_offset"] == pytest.approx(0.7)
    assert moved["CBR"] == pytest.approx(clean["CBR"])


def test_cbr_standard_load_and_area():
    # 1000 psi on 3 square inches, and 1500 psi: exactly 3000 and 4500 lbf
    lbf = 4.4482216e-3
    res = ge.cbr_test([0, 2.54, 5.08], [0, 3000 * lbf, 4500 * lbf])
    assert res["CBR_2_54"] == pytest.approx(100, rel=1e-3)
    assert res["CBR_5_08"] == pytest.approx(100, rel=1e-3)
    half = ge.field_cbr_test([0, 2.54, 5.08], [0, 5, 8], area=1935.5 / 2)
    full = ge.field_cbr_test([0, 2.54, 5.08], [0, 10, 16])
    assert half["CBR"] == pytest.approx(full["CBR"])


def test_cbr_does_not_extrapolate():
    assert np.isnan(ge.cbr_test([0, 1, 2.54, 3], [0, 2, 5, 6])["CBR_5_08"])
    with pytest.raises(ValueError, match="end at"):
        ge.cbr_test([0, 1, 2], [0, 2, 4])


def test_rendon_herrero():
    # Gs = 1 + e0 leaves 0.141 Gs^1.2; then the 2.38 power on its own
    assert ge.compression_index("rendon", e0=1.7, Gs=2.7) == pytest.approx(
        0.4643, abs=2e-4)
    ratio = (ge.compression_index("rendon", e0=1.0, Gs=2.7)
             / ge.compression_index("rendon", e0=0.0, Gs=2.7))
    assert ratio == pytest.approx(2 ** 2.38)
    with pytest.raises(ValueError, match="koppula"):
        ge.compression_index("rendon", wn=45)


# --- Soil behaviour type ------------------------------------------------------

def test_cpt_sbt_gives_no_zone_for_unusable_readings():
    # A gap, stress above qt, zero resistance and negative friction
    res = ge.cpt_sbt([80, np.nan, -5, 0, 20, 20], [1, 1, 1, 1, -1, np.nan])
    assert res["zone"] == [6, None, None, None, None, None]
    assert res["description"][1:] == [None] * 5
    assert np.isnan(res["Ic"][1:]).all()


@pytest.mark.parametrize("Qt, Fr", [(np.nan, 1), (-5, 1), (0, 1), (80, -1),
                                    (np.inf, 1), (80, np.nan)])
def test_cpt_sbt_rejects_a_single_unusable_reading(Qt, Fr):
    with pytest.raises(ValueError, match="Cannot classify"):
        ge.cpt_sbt(Qt, Fr)


def test_cpt_sbt_plot_labels_and_lines():
    import matplotlib.pyplot as plt
    ax = ge.cpt_sbt_plot([80], [1.0])["ax"]
    labels = {t.get_text()[0]: t.get_position() for t in ax.texts}
    assert sorted(labels) == list("234567")
    for zone, (Fr, Qt) in labels.items():
        assert ge.cpt_sbt(Qt, Fr)["zone"] == int(zone)
    # The lines separate neighbouring zones all along
    for line, upper in zip(ax.lines, (7, 6, 5, 4, 3)):
        for Fr, Qt in list(zip(*line.get_data()))[::40]:
            assert ge.cpt_sbt(Qt * 1.02, Fr)["zone"] == upper
            assert ge.cpt_sbt(Qt / 1.02, Fr)["zone"] == upper - 1
    plt.close("all")


# --- Classification limits ----------------------------------------------------

def test_uscs_does_not_guess_the_kind_of_fines():
    soil = dict(gravel=5, sand=87, fines=8, Cu=8, Cc=2)
    with pytest.raises(ValueError, match="LL and PL"):
        ge.classify_uscs(**soil)
    assert ge.classify_uscs(LL=0, PL=0, **soil)["symbol"] == "SW-SM"
    assert ge.classify_uscs(LL=35, PL=15, **soil)["symbol"] == "SW-SC"


@pytest.mark.parametrize("fines, symbol", [(5, "SW-SC"), (12, "SW-SC")])
def test_uscs_limits_of_the_fines_in_steps_of_a_tenth(fines, symbol):
    # Fines from 100 - gravel - sand, which is not exact in binary
    for tenths in range(1, 400):
        gravel = tenths / 10
        sand = (1000 - 10 * fines - tenths) / 10
        res = ge.classify_uscs(LL=35, PL=15, gravel=gravel, sand=sand,
                               Cu=8, Cc=2)
        assert res["symbol"] == symbol, (gravel, sand)


def test_uscs_plasticity_limits_in_steps_of_a_tenth():
    # Exact arithmetic in tenths decides; PI on or above the A-line
    for LL in range(120, 700):
        for PI in (40, 70, 71):
            above = 100 * PI >= 73 * (LL - 200)
            if LL < 500:
                want = "ML" if not above else "CL-ML" if PI <= 70 else "CL"
            else:
                want = "CH" if above else "MH"
            res = ge.classify_uscs(LL=LL / 10, PL=(LL - PI) / 10, fines=90,
                                   sand=10)
            assert res["symbol"] == want, (LL, PI)
    # On the A-line itself: 0.73 * (60 - 20) = 29.2
    assert ge.classify_uscs(LL=60, PL=30.8, fines=90,
                            sand=10)["symbol"] == "CH"


def test_aashto_limits_in_steps_of_a_tenth():
    for tenths in range(1, 400):
        res = ge.classify_aashto(LL=30, PL=25, gravel=tenths / 10,
                                 sand=(650 - tenths) / 10)
        assert res["group"] == "A-2-4", tenths  # exactly 35 % fines
    for LL in range(200, 400):
        res = ge.classify_aashto(LL=LL / 10, PL=(LL - 100) / 10, fines=60)
        assert res["group"] == "A-4", LL  # PI exactly 10


# --- Borehole log -------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_log_plot_depth_increases_downwards(n):
    import matplotlib.pyplot as plt
    profile = ge.SoilProfile([(0, 2, ge.Soil("Fill", gamma=18)),
                              (2, 8, ge.Soil("Clay", gamma=17))])
    fig = ge.log_plot({f"BH{i}": profile for i in range(n)})
    assert len(fig.axes) == n
    for ax in fig.axes:
        top, deep = (ax.transData.transform((0, z))[1] for z in (0, 8))
        assert top > deep  # higher on the page
    plt.close("all")


# --- Formulas that are not finished must say so -------------------------

def test_terzaghi_rejects_an_inclined_load():
    with pytest.raises(ValueError, match="inclin"):
        ge.bearing_capacity(10, 18, 1, 2, 30, method="terzaghi",
                            inclination=10)


@pytest.mark.parametrize("method", ["terzaghi", "meyerhof"])
def test_negative_inclination_is_rejected(method):
    with pytest.raises(ValueError):
        ge.bearing_capacity(10, 18, 1, 2, 30, method=method, inclination=-10)


@pytest.mark.parametrize("call", [
    lambda: ge.bearing_capacity(10, 18, 1, 2, 30, L=6, method="terzaghi"),
    lambda: ge.bearing_capacity(10, 18, 1, 2, 30, method="hansen",
                                inclination=10),
    lambda: ge.bearing_inclination_factors(10, 30, method="vesic"),
    lambda: ge.magnitude_scaling_factor(6, method="boulanger_idriss_2014"),
    lambda: ge.depth_reduction(40),
    lambda: ge.depth_reduction(32, method="liao_whitman_1986"),
    lambda: ge.pile_settlement(300, 200, 100, D=0.3, L=10, Es=20000,
                               qp_ult=6000),
])
def test_unfinished_formulas_warn(call):
    with pytest.warns(UserWarning):
        call()


@pytest.mark.filterwarnings("error")
def test_finished_uses_do_not_warn():
    ge.bearing_capacity(10, 18, 1, 2, 30, L=2, method="terzaghi")
    ge.bearing_capacity(10, 18, 1, 2, 30, method="terzaghi")
    ge.bearing_capacity(10, 18, 1, 2, 30, method="hansen")
    ge.bearing_capacity(10, 18, 1, 2, 30, inclination=10)
    ge.magnitude_scaling_factor(8, method="boulanger_idriss_2014")
    ge.depth_reduction(30)
    ge.depth_reduction(40, method="cetin_2004", amax=0.3, Vs12=180)


# --- Two readings that used to be accepted ------------------------------

def test_cone_resistance_below_overburden_has_no_zone():
    with pytest.raises(ValueError, match="sigma_v"):
        ge.cpt_normalize(qt=90, fs=5, sigma_v=100, sigma_v_eff=60)
    n = ge.cpt_normalize(qt=np.array([90.0, 5000.0]), fs=np.array([5.0, 50.0]),
                         sigma_v=100, sigma_v_eff=60)
    assert np.isnan(n["Qt"][0]) and np.isnan(n["Fr"][0])
    assert n["Qt"][1] == pytest.approx(4900 / 60)
    assert ge.cpt_sbt(n["Qt"], n["Fr"])["zone"][0] is None


def test_two_profiles_on_the_same_axes_keep_depth_downwards():
    import matplotlib.pyplot as plt
    p = ge.SoilProfile([(0, 5, ge.Soil(gamma=18))])
    ax = p.plot().axes[0]
    p.plot(ax=ax)
    bottom, top = ax.get_ylim()
    assert bottom > top
    plt.close("all")
