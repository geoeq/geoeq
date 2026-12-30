"""A site screening in SI units, then the same in US customary units.

Run with:  python examples/quickstart.py
"""

import geoeq as ge
from geoeq import us

print(f"GeoEq {ge.__version__}\n")

# --- SI: m, kN, kPa -------------------------------------------------------
profile = ge.SoilProfile([
    (0, 2, ge.Soil("Fill", gamma=18)),
    (2, 8, ge.Soil("Soft clay", gamma=17, gamma_sat=18.5, phi=0, c=25)),
    (8, 20, ge.Soil("Dense sand", gamma=19, gamma_sat=20.5, phi=35)),
], water_table=2.0)
print(f"Effective stress at 10 m:    {profile.effective_stress(10):.1f} kPa")

footing = ge.bearing_capacity(c=0, gamma=18, Df=1.5, B=2, L=2, phi=32)
q_all = ge.bearing_allowable(footing["q_u"], FS=3)
print(f"Allowable bearing pressure:  {q_all:.0f} kPa")

settlement = ge.settlement_primary(
    Cc=0.27, e0=0.92, H=6.0, sigma0=62, delta_sigma=20)
print(f"Consolidation settlement:    {settlement * 1000:.0f} mm")

csr = ge.liquefaction_csr(amax=0.25, sigma_v=120, sigma_v_eff=70, z=6, Mw=7.0)
crr = ge.liquefaction_crr(N160cs=12)
fs = ge.liquefaction_fos(csr["CSR"], crr["CRR"], Mw=7.0)
print(f"Safety against liquefaction: {fs['FS']:.2f}\n")

# --- US customary: ft, lb, psf, pcf ---------------------------------------
profile = us.SoilProfile([
    (0, 6, us.Soil("Fill", gamma=115)),
    (6, 26, us.Soil("Soft clay", gamma=108, gamma_sat=118, phi=0, c=500)),
    (26, 65, us.Soil("Dense sand", gamma=121, gamma_sat=130, phi=35)),
], water_table=6)
print(f"Effective stress at 33 ft:   {profile.effective_stress(33):.0f} psf")

footing = us.bearing_capacity(c=0, gamma=115, Df=5, B=6, L=6, phi=32)
q_all = us.bearing_allowable(footing["q_u"], FS=3)
print(f"Allowable bearing pressure:  {q_all:.0f} psf")

settlement = us.settlement_primary(
    Cc=0.27, e0=0.92, H=20, sigma0=1300, delta_sigma=400)
print(f"Consolidation settlement:    {settlement:.1f} in\n")

print("Units of us.settlement_primary:")
print(us.units("settlement_primary"))
