"""Exact scalar checks for Wishart and Meixner, using rational arithmetic."""
from fractions import Fraction as F
from math import comb, factorial

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def add(p, q):
    out = [F(0)] * max(len(p), len(q))
    for poly in p, q:
        for i, x in enumerate(poly):
            out[i] += x
    return out


def scale(p, x):
    return [x*y for y in p]


def walks(n, first, v, a, r):
    # Powers of the tridiagonal matrix in the monic polynomial basis.
    # first is a polynomial in the label D. Each result is a polynomial too.
    state = [[F(1)]]
    yield state[0]
    for _ in range(n):
        nxt = [[] for _ in range(len(state)+1)]
        for j, p in enumerate(state):
            nxt[j+1] = add(nxt[j+1], p)
            if j:
                nxt[j] = add(nxt[j], scale(p, a))
                nxt[j-1] = add(nxt[j-1], scale(p, v if j == 1 else r))
            else:
                for k, x in enumerate(first):
                    nxt[0] = add(nxt[0], [F(0)]*k+scale(p, x))
        state = nxt
        yield state[0]


def jacobi(n, u, v, a, r):
    return [p[0] for p in walks(n, [u], v, a, r)]


def narayana(n, rate):
    return [F(1)] + [sum(F(comb(k, j)*comb(k, j-1), k)*rate**j
                         for j in range(1, k+1)) for k in range(1, n+1)]


def affine(m, c, u):
    return [sum(comb(k, j)*c**j*u**(k-j)*m[j] for j in range(k+1))
            for k in range(len(m))]


def from_cumulants(kappa):
    # m(z)=1+sum kappa_j (z*m(z))^j. Store coefficients of powers of m.
    n = len(kappa)-1
    powers = [[F(1)]+[F(0)]*n for _ in range(n+1)]
    for k in range(1, n+1):
        powers[1][k] = sum(kappa[j]*powers[j][k-j] for j in range(1, k+1))
        for j in range(2, n-k+1):
            powers[j][k] = sum(powers[1][i]*powers[j-1][k-i] for i in range(k+1))
    return powers[1]


def verify(n=16):
    for q in range(1, 13):
        tree = jacobi(n, 0, q, 0, q-1)
        shifted = affine(narayana(n, q-1), 1, -q)
        assert tree == [x if k % 2 == 0 else 0 for k, x in enumerate(shifted)]
        if q <= 4:
            print("q=%d, even moments through order 6:" % q, *tree[2:7:2])
    for u, w in [(F(1, 3), F(-1, 2)), (F(3, 2), F(-1, 2)), (F(2), F(-1, 2))]:
        a, r = u+w, 1+u*w
        target = jacobi(n, 0, 1, a, r)
        lhs = [F(0)]*(n+1)
        for label, jump in [(u, w), (w, u)]:
            prob, rate = jump/(jump-label), r/jump**2
            m = affine(narayana(n, rate), jump, label-jump*rate)
            lhs = add(lhs, scale(m, prob))
        assert target == lhs
    tests = 0
    for a in map(F, ['-3/2', '0', '2']):
        for b in map(F, ['-1', '-2/3', '-1/2', '0', '1/8', '1', '3']):
            r = 1+b
            target = jacobi(n, 0, 1, a, r)
            for i in range(5):
                v = min(1, r)*F(i, 4)
                labels = jacobi(n, 0, 1-v, a, r-v)
                mixture = [sum(x*y for x, y in zip(poly, labels))
                           for poly in walks(n, [0, 1], v, a, r)]
                assert target == mixture
                tests += 1
            if b >= 0:
                seed = jacobi(n-2, a, b, a, b)
                assert from_cumulants([0, 0]+seed) == target
    print("%d Jacobi mixtures checked through degree %d." % (tests, n))
    bp = from_cumulants([0, 0]+[factorial(k-1) for k in range(2, n+1)])
    meix = jacobi(n, 0, 1, 2, 2)
    cycles = from_cumulants([0, 0]+[1]*(n-1))
    assert [bp[4], meix[4], cycles[4]] == [8, 7, 3]
    # For the reciprocal of a rate-two free Poisson variable,
    # z^2 G^2+(1-3z)G+2=0, so its moment series satisfies M^2 - 3M + 2 + w M=0.
    inverse = affine(meix, 1, 1)
    for k in range(1, n+1):
        assert inverse[k] == inverse[k-1]+sum(inverse[j]*inverse[k-j] for j in range(1, k))
    print("All scalar tests passed.")


if __name__ == "__main__":
    verify()
