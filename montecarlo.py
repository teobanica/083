"""End-to-end Monte Carlo of the linear transposition models (Sections 5-6).

One complex Gaussian column (M = 1), block size n prime, A = f(U) with
U(i,j) = (2i-j, i).  Weights from Lemma 5.3 and Proposition 5.4.
  * nu_{2,1}, the free Meixner partner of the centered exponential, with
    E X = 0 exactly: moments 0, 1, 2, 7.
  * the arcsine of variance one from two sectors (labels u = +-1/sqrt 2,
    v = 1/2, rho = delta_{-u}), sharing the Gaussian entries: moments 0, 1, 0, 3/2.
We compare with the free moments built from kappa_p = t tr A^p (Theorem 5.2),
and with the limit.  Errors should be O(1/d) plus finite-t effects.
"""
import numpy as np

rng = np.random.default_rng(7)


def quantile_J(ys, t, v, npts):
    # law of J: given y, the two roots of x^2 - y x - v/t, weights making mean 0
    disc = np.sqrt(ys*ys + 4*v/t)
    xp, xm = (ys + disc)/2, (ys - disc)/2
    vals = np.concatenate([xm, xp])
    wts = np.concatenate([xp/(xp - xm), -xm/(xp - xm)])/len(ys)
    order = np.argsort(vals)
    vals, cdf = vals[order], np.cumsum(wts[order])
    probs = (np.arange(1, npts+1) - 0.5)/npts
    return vals[np.searchsorted(cdf, probs).clip(0, len(vals)-1)]


def sc_quantiles(a, b, m):
    # midpoint quantiles of SC(a,b)
    s = np.linspace(-2, 2, 200001)
    dens = np.sqrt(np.clip(4 - s*s, 0, None))
    cdf = np.cumsum(dens); cdf /= cdf[-1]
    p = (np.arange(1, m+1) - 0.5)/m
    return a + np.sqrt(b)*np.interp(p, cdf, s)


def symbol(n, t, u, v, ys):
    f = np.zeros(n)
    if v > 0:
        f[1:] = quantile_J(ys, t, v, n-1)
    # trace weights: 1 has multiplicity 2n-1, the other roots n-1
    trf = ((2*n-1)*f[0] + (n-1)*f[1:].sum())/n**2
    f = f + u/t - trf
    return f


def model(n, B, f):
    """X for A = f(U): blocks X[(x,a),(y,b)] = sum_ij B_xi conj(B_yj) phi(e_ij)_ab."""
    d = B.shape[0]
    c = np.fft.fft(f)/n                        # A = sum_k c_k U^k, eigenvalue omega^j
    X4 = np.zeros((d, n, d, n), dtype=complex)
    Bc = B.conj()
    a_idx, b_idx = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    # k = 0: phi(e_ij) = delta_ij I
    W = B @ Bc.T
    for a in range(n):
        X4[:, a, :, a] += c[0]*W
    for k in range(1, n):
        kinv = pow(k, -1, n)
        dlt = (a_idx - b_idx)*kinv % n          # (i - j)/k with i - j = a - b
        I = (a_idx + dlt) % n
        J = (b_idx + dlt) % n
        X4 += c[k]*np.einsum('xab,yab->xayb', B[:, I], Bc[:, J])
    X = X4.reshape(d*n, d*n)
    assert np.allclose(X, X.conj().T, atol=1e-10)
    return np.linalg.eigvalsh(X)


def check_shear_convention(n=5):
    # U e_{ij} -> e_{2i-j, i}: Choi map e_ij -> e_{j, 2j-i}, e.g. e_10 -> e_04 at n=5
    # and the k-th power sends e_ij to e_{i-(i-j)/k, j-(i-j)/k}
    i, j = 1, 0
    out = []
    for k in range(1, n):
        dl = (i - j)*pow(k, -1, n) % n
        out.append(((i - dl) % n, (j - dl) % n))
    assert out == [(0, 4), (3, 2), (4, 3), (2, 1)]


def free_moments(kappa, p):
    # moments from free cumulants via the functional equation
    m = [1.0] + [0.0]*p
    for k in range(1, p+1):
        tot, P = 0.0, [1.0] + [0.0]*p
        for s in range(1, k+1):
            P = [sum(P[i]*m[jj-i] for i in range(jj+1)) for jj in range(p+1)]
            tot += kappa[s]*P[k-s]
        m[k] = tot
    return m


def trace_powers(f, n, t, p):
    mult = np.full(n, n-1.0); mult[0] = 2*n-1
    return [0.0] + [t*np.sum(mult*f**q)/n**2 for q in range(1, p+1)]


def run(label, n, d, reps, sectors, limit):
    t = n/d
    ms, vr, pred = [], 0.0, np.zeros(5)
    syms = [symbol(n, t, u, v, ys) for (u, v, ys) in sectors]
    for f in syms:
        pred += np.array(free_moments(trace_powers(f, n, t, 4), 4))/len(syms)
        vr += trace_powers(f, n, t, 2)[2]/len(syms)      # v(X) = t tr A^2
    for _ in range(reps):
        B = (rng.normal(size=(d, n)) + 1j*rng.normal(size=(d, n)))/np.sqrt(2*d)
        ev = np.concatenate([model(n, B, f) for f in syms])
        ms.append([np.mean(ev**q) for q in range(1, 5)])
    ms = np.mean(ms, axis=0)
    print("  %-9s n=%3d d=%d t=%5.1f: MC %s | kappa-formula %s | limit %s | v(X) = %.3f"
          % (label, n, d, t, " ".join("%6.3f" % x for x in ms),
             " ".join("%6.3f" % x for x in pred[1:]),
             " ".join("%4.1f" % x for x in limit), vr))


if __name__ == "__main__":
    check_shear_convention()
    print("moments m1..m4; kappa-formula = free moments of kappa_p = t tr A^p (Theorem 5.2)")
    semi = [(0.0, 1.0, np.array([0.0]))]
    meix = [(0.0, 1.0, sc_quantiles(2.0, 1.0, 4000))]
    s2 = 1/np.sqrt(2)
    coin = [(s2, 0.5, np.array([-s2])), (-s2, 0.5, np.array([s2]))]
    for n, d, reps in [(101, 4, 3), (101, 8, 2), (211, 8, 2)]:
        run("semicircle", n, d, reps, semi, (0, 1, 0, 2))
        run("nu_{2,1}", n, d, reps, meix, (0, 1, 2, 7))
        run("arcsine", n, d, reps, coin, (0, 1, 0, 1.5))
