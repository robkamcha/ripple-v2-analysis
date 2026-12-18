#!/usr/bin/env python3
"""NS tidal deformability for the SXS BHNS simulations.

The SXS catalogue gives the EOS of each BHNS simulation (a Gamma-law polytrope or a
two-piece piecewise polytrope, in G = c = M_sun = 1 units, rho = rest-mass density) and
the NS mass, but not Lambda.  IMRPhenomNSBH needs Lambda_2, so it is computed here from a
TOV + l=2 Love-number solve (Hinderer 2008, in the form of Postnikov, Prakash & Lattimer
2010), and written to ``bhns_lambda.json`` for the NR driver.

Assumptions, because the catalogue does not say:
  * the quoted NS mass (1.4, and 1.35 for SXS:BHNS:0003) is the gravitational mass of the
    isolated star;
  * the polytrope energy density is  e = rho + p / (Gamma - 1)  (cold ideal-fluid), and for
    the piecewise polytrope it is continuous across the break (Read et al. 2009).

Checks (``--check``): Newtonian n = 1 limit k2 -> (15 - pi^2) / (2 pi^2) = 0.2599 at small
compactness, and the K = 100, Gamma = 2, rho_c = 1.28e-3 reference star (M = 1.40).
"""
import argparse
import json
import re
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# cgs -> G = c = M_sun = 1
_G, _C, _MSUN = 6.67430e-8, 2.99792458e10, 1.98841e33
_RHO_U = _C**6 / (_G**3 * _MSUN**2)        # g cm^-3 per geometric unit of density
_P_U = _C**8 / (_G**3 * _MSUN**2)          # dyn cm^-2 per geometric unit of pressure
_KM_PER_MSUN = _G * _MSUN / _C**2 / 1e5    # km per M_sun of length


class Polytrope:
    """Piecewise polytrope p = K_i rho^Gamma_i, e = (1 + a_i) rho + p / (Gamma_i - 1).

    ``rho_breaks`` are the rest-mass densities where the pieces join; with no breaks it is
    a single Gamma-law polytrope.
    """

    def __init__(self, gammas, K0, rho_breaks=()):
        self.G = list(map(float, gammas))
        self.rb = list(map(float, rho_breaks))
        assert len(self.G) == len(self.rb) + 1
        self.K = [float(K0)]
        self.a = [0.0]
        for i, rb in enumerate(self.rb):
            Ki = self.K[i] * rb ** (self.G[i] - self.G[i + 1])      # p continuous
            e_below = ((1 + self.a[i]) * rb + self.K[i] * rb ** self.G[i] / (self.G[i] - 1))
            ai = e_below / rb - 1 - Ki * rb ** (self.G[i + 1] - 1) / (self.G[i + 1] - 1)
            self.K.append(Ki)
            self.a.append(ai)
        self.p_breaks = [self.K[i] * rb ** self.G[i] for i, rb in enumerate(self.rb)]

    def _piece_p(self, p):
        return sum(p > pb for pb in self.p_breaks)

    def rho(self, p):
        i = self._piece_p(p)
        return (p / self.K[i]) ** (1.0 / self.G[i])

    def eps(self, p):
        i = self._piece_p(p)
        rho = (p / self.K[i]) ** (1.0 / self.G[i])
        return (1 + self.a[i]) * rho + p / (self.G[i] - 1)

    def deps_dp(self, p):
        """1 / c_s^2 = d e / d p = (e + p) / (Gamma p)  for a cold polytrope piece."""
        i = self._piece_p(p)
        return (self.eps(p) + p) / (self.G[i] * p)


def _rhs(r, y, eos):
    p, m, yy = y
    p = max(p, 1e-300)
    e = eos.eps(p)
    f = 1.0 - 2.0 * m / r
    dp = -(e + p) * (m + 4 * np.pi * r**3 * p) / (r**2 * f)
    dm = 4 * np.pi * r**2 * e
    F = (1.0 - 4 * np.pi * r**2 * (e - p)) / f
    Q = (4 * np.pi * (5 * e + 9 * p + (e + p) * eos.deps_dp(p) - 6.0 / (4 * np.pi * r**2)) / f
         - 4.0 * ((m + 4 * np.pi * r**3 * p) / (r**2 * f)) ** 2)
    dy = -(yy**2 + yy * F + r**2 * Q) / r
    return [dp, dm, dy]


def star(eos, p_c):
    """(M, R, y_R) of the TOV star with central pressure p_c, geometric units."""
    r0 = 1e-6
    e_c = eos.eps(p_c)
    y0 = [p_c - 2 * np.pi / 3 * (e_c + p_c) * (e_c + 3 * p_c) * r0**2,
          4 * np.pi / 3 * e_c * r0**3, 2.0]
    surf = lambda r, y, eos: y[0] - 1e-13 * p_c      # noqa: E731
    surf.terminal, surf.direction = True, -1
    sol = solve_ivp(_rhs, [r0, 200.0], y0, args=(eos,), events=surf, method="DOP853",
                    rtol=1e-11, atol=[1e-30, 1e-18, 1e-12])
    p, m, yy = sol.y[:, -1]
    return m, sol.t[-1], yy


def k2_love(C, y):
    # the closed form cancels ~4 orders of magnitude at small C: evaluate in extended precision
    C, y = np.longdouble(C), np.longdouble(y)
    num = (8 * C**5 / 5) * (1 - 2 * C) ** 2 * (2 + 2 * C * (y - 1) - y)
    den = (2 * C * (6 - 3 * y + 3 * C * (5 * y - 8))
           + 4 * C**3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C**2 * (1 + y))
           + 3 * (1 - 2 * C) ** 2 * (2 - y + 2 * C * (y - 1)) * np.log(1 - 2 * C))
    return num / den


def neutron_star(eos, mass):
    """Star of gravitational mass ``mass`` on the stable branch: dict(M, R_km, C, k2, Lambda)."""
    # scan central pressure for the maximum-mass star, then solve on the stable side
    pcs = np.logspace(-9, -2.5, 60)
    ms = np.array([star(eos, pc)[0] for pc in pcs])
    imax = int(np.argmax(ms))
    if mass >= ms[imax]:
        raise ValueError(f"mass {mass} above the maximum mass {ms[imax]:.4f}")
    lo = pcs[0]
    assert ms[0] < mass, "lowest scanned central pressure already above the target mass"
    hi = pcs[imax]
    pc = brentq(lambda x: star(eos, x)[0] - mass, lo, hi, xtol=1e-22, rtol=1e-12)
    M, R, yR = star(eos, pc)
    C = M / R
    k2 = k2_love(C, yR)
    return dict(M=M, R_km=R * _KM_PER_MSUN, C=C, k2=float(k2), Lambda=float(2.0 / 3.0 * k2 / C**5),
                p_c=pc, M_max=float(ms[imax]))


def parse_eos(s):
    """SXS ``EOS`` metadata string -> Polytrope."""
    m = re.fullmatch(r"polytrope\(kappa=([\d.]+),\s*gamma=([\d.]+)\)", s.strip())
    if m:
        return Polytrope([float(m[2])], float(m[1]))
    m = re.fullmatch(r"Gamma\(Gamma=([\d.]+);\s*Kappa=([\d.]+)\*([\d.]+);\)", s.strip())
    if m:
        return Polytrope([float(m[1])], float(m[2]) * float(m[3]))
    m = re.fullmatch(r"Gamma\(Gamma=([\d.]+);\s*Kappa=([\d.]+);\)", s.strip())
    if m:
        return Polytrope([float(m[1])], float(m[2]))
    m = re.fullmatch(r"PiecewisePolytrope\(Gammas=([\d.]+),([\d.]+);\s*Transition Rhos=([\d.eE+-]+);"
                     r"\s*Kappa0=([\d.]+)\)", s.strip())
    if m:
        return Polytrope([float(m[1]), float(m[2])], float(m[4]), [float(m[3])])
    raise ValueError(f"unrecognised EOS string: {s!r}")


def run_checks():
    ok = True
    # 1. Newtonian n=1 polytrope: k2 -> (15 - pi^2) / (2 pi^2) as C -> 0.  GR lowers k2
    #    roughly linearly in C, so extrapolate two small-C stars to C = 0.
    eos = Polytrope([2.0], 100.0)
    pts = []
    for pc in (1e-9, 1e-8):
        M, R, yR = star(eos, pc)
        pts.append((M / R, float(k2_love(M / R, yR))))
        print(f"  n=1, p_c={pc:.0e}: C={pts[-1][0]:.5f}  k2={pts[-1][1]:.5f}")
    (c0, k0), (c1, k1) = pts
    k2_extrap = k0 - c0 * (k1 - k0) / (c1 - c0)
    print(f"  extrapolated k2(C->0) = {k2_extrap:.5f}  (Newtonian {(15 - np.pi**2) / (2 * np.pi**2):.5f})")
    ok &= abs(k2_extrap - (15 - np.pi**2) / (2 * np.pi**2)) < 5e-4
    # 2. K=100 Gamma=2 reference star, rho_c = 1.28e-3: M ~ 1.4 (gravitational, Einstein Toolkit TOV demo)
    rho_c = 1.28e-3
    M, R, yR = star(eos, 100.0 * rho_c**2)
    print(f"  K=100 Gamma=2, rho_c=1.28e-3: M={M:.4f}  (reference ~1.40)")
    ok &= abs(M - 1.40) < 0.02
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run the solver checks and exit")
    ap.add_argument("--out", default="bhns_lambda.json")
    args = ap.parse_args()

    if args.check:
        print("solver checks:")
        sys.exit(0 if run_checks() else 1)

    import sxs
    df = sxs.load("simulations", tag="v3.0.0").dataframe
    out = {}
    for nr_id in sorted(i for i in df.index if i.startswith("SXS:BHNS:")):
        eos_s = df.loc[nr_id, "EOS"]
        m_ns = float(df.loc[nr_id, "reference_mass2"])
        ns = neutron_star(parse_eos(eos_s), m_ns)
        out[nr_id] = dict(eos=eos_s, m_ns=m_ns, **{k: float(v) for k, v in ns.items()})
        print(f"{nr_id}  M_NS={m_ns:.3f}  R={ns['R_km']:.2f} km  C={ns['C']:.4f}  "
              f"k2={ns['k2']:.4f}  Lambda={ns['Lambda']:.1f}  (M_max={ns['M_max']:.3f})  {eos_s}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
