"""Finite rational checks for the common Jacobi tail and the two rate bounds."""
from fractions import Fraction as F

from meixner import from_cumulants

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def strip_inverse(tail, variance):
    # G(z) = 1/(z-variance*G_tail(z)). Append the first Jacobi vertex.
    out = [F(1), F(0)]
    for k in range(len(tail)):
        out.append(variance*sum(tail[i]*out[k-i] for i in range(k+1)))
    return out


def cumulants(m):
    # Invert m = 1 + sum kappa_j (x*m)^j as a triangular system.
    c = [F(0)]
    for n in range(1, len(m)):
        c.append(m[n]-from_cumulants(c+[F(0)])[n])
    return c


def quadrature(m):
    # Formal integration on polynomials of degree <= n via Lagrange basis.
    # The weights need not be positive. These are not the label probabilities.
    n = len(m)-1
    nodes = list(range(n+1))
    for x in nodes:
        poly = [F(1)]
        for y in nodes:
            if x != y:
                ext = [F(0)] + poly + [F(0)]
                poly = [(ext[i]-y*ext[i+1])/(x-y) for i in range(len(poly)+1)]
        yield x, sum(a*b for a, b in zip(m, poly))


def mixture(rho, v, n=12):
    # rho represents the shifted free cumulants at u=0, divided by v.
    moments = [sum(w*x**j for x, w in rho) for j in range(n-1)]
    tail_c = cumulants(moments)
    tail_c[2] += v
    target = strip_inverse(from_cumulants(tail_c), F(1))
    labels = strip_inverse(moments, 1-v)
    mixed = [F(0)]*(n+1)
    for u, weight in quadrature(labels):
        ck = [F(0), F(u)]+[v*sum(w*(x-u)**j for x, w in rho) for j in range(n-1)]
        cond = from_cumulants(ck)
        for k in range(n+1):
            mixed[k] += weight*cond[k]
    assert labels[2] == 1-v and mixed == target


def bound_signs(q, rounded):
    # Rational enclosure for y^3 with 3y-y^3 = 2(1-2/q).
    a, b = F(0), F(1)
    for _ in range(60):
        x = (a+b)/2
        if 3*x-x**3 < 2*(1-F(2, q)):
            a = x
        else:
            b = x
    assert round(10**6*a**3) == round(10**6*b**3) == rounded
    print("q=%d, maximal free summand variance %.6f" % (q, rounded/10**6))


def rate():
    # Test (s+1)(1+sqrt(1+s^2)-s) against 8. At equality
    # (1+s)^2(1+s^2) = (7+s^2)^2, i.e. (1+s^2)s = 6*s^2+24.
    # Both sides are positive, so compare squared quantities for T=s^2.
    def diff(t):
        return t*(1+t)**2-(6*t+24)**2
    assert diff(F(4128, 100)) < 0
    assert diff(F(41288895, 10**6)) < 0 < diff(F(41288897, 10**6))
    print("Three signs: the rate threshold for the mixture test is in (41.288895, 41.288897).")


if __name__ == "__main__":
    for rho in [[(F(1), F(1))],
                [(F(-1), F(1, 3)), (F(2), F(2, 3))],
                [(F(-2), F(1, 5)), (F(0), F(1, 2)), (F(1, 2), F(3, 10))]]:
        for v in [F(0), F(1, 5), F(2, 3), F(1)]:
            mixture(rho, v)
    print("12 common-tail mixtures checked through degree 12.")
    for q, val in [(2, 0), (3, 11554), (4, 41889), (5, 77156), (10, 225199)]:
        bound_signs(q, val)
    rate()
