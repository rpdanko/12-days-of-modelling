"""Exact long-run numbers of one cell held in constant food, from the rules of chemo.py: the joint chain of (tags,
motor) is solved for its stationary law (pi Q = 0, scipy sparse LU) on a range of tag counts wide enough that the mass
outside is below 1e-12 (checked). Gives the share of time tumbling and tumbles per second, for any CheR and CheB."""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import chemo as ch


def stationary(c, cher=ch.CHER, cheb=ch.CHEB, memory=ch.MEMORY, half=600):
    kR, kB, w, ak = ch.derived(memory)
    hh = ch.HILL / 2
    m_c = ch.adapted_me(c, ch.set_point(cher, cheb, memory))
    me = np.arange(m_c - half, m_c + half + 1)
    f = ch.TEAM * ch.E1 * (ch.M0 - me / ch.RECEPTORS) + ch.phi(c)
    a = 1.0 / (1.0 + np.exp(f))
    up, dn = kR * cher * (1 - a), kB * cheb * a
    rt, tr = np.minimum(w * (a / ak) ** hh, ch.MOTOR_MAX), np.minimum(w * (ak / a) ** hh, ch.MOTOR_MAX)
    n = len(me)
    idx = lambda i, s: 2 * i + s                           # s = 0 running, 1 tumbling
    rows, cols, vals = [], [], []
    for i in range(n):
        for s in (0, 1):
            k = idx(i, s)
            out = 0.0
            if i + 1 < n:
                rows.append(k); cols.append(idx(i + 1, s)); vals.append(up[i]); out += up[i]
            if i > 0:
                rows.append(k); cols.append(idx(i - 1, s)); vals.append(dn[i]); out += dn[i]
            r = rt[i] if s == 0 else tr[i]
            rows.append(k); cols.append(idx(i, 1 - s)); vals.append(r); out += r
            rows.append(k); cols.append(k); vals.append(-out)
    Q = sp.csr_matrix((vals, (rows, cols)), shape=(2 * n, 2 * n))
    A = Q.T.tolil()
    A[0, :] = 1.0                                          # replace one balance equation by sum(pi) = 1
    b = np.zeros(2 * n); b[0] = 1.0
    pi = sla.spsolve(A.tocsc(), b)
    pi = np.maximum(pi, 0); pi /= pi.sum()
    p = pi.reshape(n, 2)
    edge = p[:5].sum() + p[-5:].sum()
    assert edge < 1e-12, edge
    return dict(tumbling=float(p[:, 1].sum()), tumbles_per_s=float((p[:, 0] * rt).sum()),
                mean_A=float((p.sum(1) * a).sum()), sd_A=float(math.sqrt(max((p.sum(1) * a * a).sum() - (p.sum(1) * a).sum() ** 2, 0))),
                edge_mass=float(edge))


def averaged(c=0.0, cher=ch.CHER, cheb=ch.CHEB, memory=ch.MEMORY):
    """The averaged (mean, ODE) model: the tags sit where the signal is exactly the set point; no spread."""
    kR, kB, w, ak = ch.derived(memory)
    a = ch.set_point(cher, cheb, memory)
    rt, tr = min(w * (a / ak) ** (ch.HILL / 2), ch.MOTOR_MAX), min(w * (ak / a) ** (ch.HILL / 2), ch.MOTOR_MAX)
    return dict(tumbling=rt / (rt + tr), tumbles_per_s=rt * tr / (rt + tr), A=a)
