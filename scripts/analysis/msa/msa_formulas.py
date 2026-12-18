"""LAL's MSA initialisation up to Omega_z,0, in mpmath or plain float64.

The formulas of LALSimIMRPhenomX_precession.c, with the roots of the spin cubic taken either from
LAL's trigonometric formula (``roots="trig"``) or from ripple's deflated cubic
(``roots="deflated"``). See arXiv:1703.03967.
"""

import math

import mpmath as mp

# Constants as LAL has them (lalsimulation), used by ``msa``.
F_REF = 5.0
MSUN_SI, G_SI, C_SI = 1.988409870698050731911960804878414216e30, 6.6743e-11, 299792458.0


class MP:
    """mpmath at the current mp.dps"""

    f = staticmethod(lambda x: mp.mpf(x))
    sqrt, cbrt = staticmethod(lambda x: mp.sqrt(x)), staticmethod(lambda x: mp.cbrt(x))
    acos, cos = staticmethod(lambda x: mp.acos(x)), staticmethod(lambda x: mp.cos(x))
    pi = property(lambda self: +mp.pi)


class F64:
    """IEEE float64 with glibc's libm, as LAL"""

    f = staticmethod(float)
    sqrt, cbrt = staticmethod(math.sqrt), staticmethod(math.cbrt)
    acos, cos = staticmethod(math.acos), staticmethod(math.cos)
    pi = math.pi


def solve_cubic(B, C, D, K, roots):
    """Roots of x^3 + B x^2 + C x + D in backend K: LAL's trigonometric formula (roots='trig') or
    ripple's isolated root + deflation ('deflated'). Returns (S3sq, Smsq, Spsq, a), with the pair
    as LAL takes it (|.|) and a the clamped arccos argument."""
    f = K.f
    # trigonometric solve (LAL :3110-3156)
    B2 = B * B
    p = C - B2 / 3
    qc = f(2) / 27 * (B2 * B) - B * C / 3 + D
    R = K.sqrt(-p / 3)
    a = f(1.5) * qc / p / R
    a = max(min(a, f(1)), f(-1))
    th = K.acos(a) / 3
    t = [
        2 * R * K.cos(th - 4 * K.pi / 3) - B / 3,
        2 * R * K.cos(th - 2 * K.pi / 3) - B / 3,
        2 * R * K.cos(th) - B / 3,
    ]
    hi, lo = max(t), min(t)
    if roots == "trig":
        # LAL picks the middle root out of the three (LAL :3157-3187)
        picked = next((x for x in (t[2], t[0]) if hi - x > 0 and lo - x < 0), t[1])
        S3sq, Smi2, Spl2 = lo, abs(picked), abs(hi)
    else:  # ripple's deflation
        mid = t[0] + t[1] + t[2] - hi - lo
        collides = (hi - mid) <= (mid - lo)
        r_iso = lo if collides else hi
        s_dir = -B - r_iso
        p_dir = C - r_iso * s_dir
        if abs(r_iso) > abs(s_dir):
            p_pair = -D / r_iso
            s_pair = (C - p_pair) / r_iso
        else:
            s_pair, p_pair = s_dir, p_dir
        disc = K.sqrt(max(s_pair * s_pair - 4 * p_pair, f(0)))
        ph, pl = (s_pair + disc) / 2, (s_pair - disc) / 2
        Smi2, Spl2 = (abs(pl), abs(ph)) if collides else (abs(ph), abs(r_iso))
        S3sq = r_iso if collides else pl
    return S3sq, Smi2, Spl2, a


def msa(row, K, roots):
    """MSA initialisation for one CSV row, all arithmetic in backend K; roots = 'trig' or
    'deflated'. Returns the three roots S3^2 <= S-^2 <= S+^2 (S3^2 signed, the pair as LAL takes
    them, |.|), e = 1 + a (a the arccos argument) and Omegaz0."""
    f = K.f
    m1, m2 = f(row.m1), f(row.m2)
    chi1 = [f(row.s1x), f(row.s1y), f(row.s1z)]
    chi2 = [f(row.s2x), f(row.s2y), f(row.s2z)]
    M = m1 + m2
    x1, x2 = m1 / M, m2 / M
    eta, q = x1 * x2, x2 / x1
    delta = (1 - q) / (1 + q)
    S1 = [c * x1 * x1 for c in chi1]
    S2 = [c * x2 * x2 for c in chi2]
    v0 = K.cbrt(K.pi * M * f(MSUN_SI) * f(G_SI) / (f(C_SI) * f(C_SI) * f(C_SI)) * f(F_REF))
    L = eta / v0
    J = K.sqrt((S1[0] + S2[0]) ** 2 + (S1[1] + S2[1]) ** 2 + (L + S1[2] + S2[2]) ** 2)
    Seff = (1 + q) * S1[2] + (1 + 1 / q) * S2[2]
    S1n2 = (chi1[0] ** 2 + chi1[1] ** 2 + chi1[2] ** 2) * x1**4
    S2n2 = (chi2[0] ** 2 + chi2[1] ** 2 + chi2[2] ** 2) * x2**4
    J2, L2 = J * J, L * L
    J2mL2 = J2 - L2
    B = (L2 + S1n2) * q + 2 * L * Seff - 2 * J2 - S1n2 - S2n2 + (L2 + S2n2) / q
    C = (
        J2mL2**2
        - 2 * L * Seff * J2mL2
        - 2 * ((1 - q) / q) * L2 * (S1n2 - q * S2n2)
        + 4 * eta * L2 * Seff**2
        - 2 * delta * (S1n2 - S2n2) * Seff * L
        + 2 * ((1 - q) / q) * (q * S1n2 - S2n2) * J2
    )
    D = (
        ((1 - q) / q) * (S2n2 - q * S1n2) * J2mL2**2
        + delta**2 * (S1n2 - S2n2) ** 2 * L2 / eta
        + 2 * delta * L * Seff * (S1n2 - S2n2) * J2mL2
    )
    S3sq, Smi2, Spl2, a = solve_cubic(B, C, D, K, roots)
    # roots -> Omegaz0 (LAL :2516-2817)
    SAv2 = (Spl2 + Smi2) / 2
    c1 = (J2 - L2 - SAv2) / (2 * L) * eta
    eta2 = eta * eta
    cp, cm = Spl2 * eta2 - c1 * c1, Smi2 * eta2 - c1 * c1
    aw = (
        -3
        * (1 + q)
        / q
        * (2 * (1 + q) * eta2 * Seff * c1 - (1 + q) * c1 * c1 + (1 - q) * eta2 * (S1n2 - S2n2))
    )
    return dict(
        S3sq=S3sq,
        Smsq=Smi2,
        Spsq=Spl2,
        e=1 + a,
        Omegaz0=f(0.5) + f(0.75) / eta + aw / (4 * K.sqrt(abs(cp * cm))),
    )
