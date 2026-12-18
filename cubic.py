#!/usr/bin/env python3
"""Check the cubic variance bound by exact arithmetic, standard library only.

All test matrices are real symmetric. The input dimension m includes any
copies, and n is the output dimension. Gamma transposes the input leg.
For X=(B tensor I) A (B* tensor I) we use the expected normalized trace.
The variance of each complex entry of B is 1/d.

We compute the entire quadratic norm E tr (X^2-alpha X-beta I)^2 by Wick
permutations, then recover it independently from its three Gaussian degrees.
For the cubic, we compare the two leading exchanges against T_3 and the
signed term tau(W Q W Q). We also test the scalar inequality with rational
arguments and enclose the three numerical bounds by rational bisection.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product


def check(ok):
    if not ok:
        raise ArithmeticError("cubic check failed")


def mat(n, entry):
    return tuple(tuple(entry(i, j) for j in range(n)) for i in range(n))


def eye(n):
    return mat(n, lambda i, j: int(i == j))


def add(*args):
    return mat(len(args[0]), lambda i, j: sum(a[i][j] for a in args))


def scale(a, x):
    return tuple(tuple(x * v for v in row) for row in a)


def mul(a, b):
    return tuple(tuple(sum(x*y for x, y in zip(row, col))
                       for col in zip(*b)) for row in a)


def square(a):
    return mul(a, a)


def trace(a):
    return sum(a[i][i] for i in range(len(a)))


def cycles(s):
    used = set()
    k = 0
    for i in range(len(s)):
        if i not in used:
            k += 1
            while i not in used:
                used.add(i)
                i = s[i]
    return k


def cubic(a, m, d, alpha, beta):
    size = len(a)
    n = size // m
    check(n*m == size)
    check(all(a[i][j] == a[j][i] for i, j in product(range(size), repeat=2)))

    def gamma(h):
        return mat(size, lambda i, j: h[(j//n)*n+i%n][(i//n)*n+j%n])

    def extend(h):
        return mat(size, lambda i, j: h[i%n][j%n] if i//n == j//n else 0)

    def partial(h):
        return mat(n, lambda i, j: F(sum(h[q*n+i][q*n+j] for q in range(m)), d))

    def eta(h):
        return partial(mul(mul(a, extend(h)), a))

    def tau(h):
        return F(d, n) * trace(h)

    def tr(h):
        return F(trace(h), n)

    D = partial(a)
    K = eta(eye(n))
    # Row sum bound ensures K+D^2 <= I, without numerical eigenvalues.
    check(max(sum(map(abs, row)) for row in add(K, square(D))) <= 1)
    Q = scale(gamma(a), F(1, d))
    W = scale(gamma(square(a)), F(1, d))
    U = extend(D)
    H = add(square(a), mul(a, U), mul(U, a), scale(a, -alpha))
    E = scale(gamma(H), F(1, d))
    check(E == add(W, mul(Q, U), mul(U, Q), scale(Q, -alpha)))
    correction = tau(square(mul(W, Q)))
    bound = tau(square(E)) + tau(mul(square(square(Q)), add(square(W), square(U))))
    lower = tau(square(E)) + tau(square(square(Q)))
    check(-2*correction <= bound <= lower)

    blocks = [mat(n, lambda i, j: a[r*n+i][s*n+j])
              for r, s in product(range(m), repeat=2)]

    @lru_cache(None)
    def word(t):
        return mul(word(t[:-1]), blocks[t[-1]]) if t else eye(n)

    @lru_cache(None)
    def wick(s):
        p = len(s)
        pi = [None]*p
        for i, j in enumerate(s):
            pi[j] = (i+1) % p
        w = cycles(pi)
        total = 0
        for t in product(range(m), repeat=p):
            indices = tuple(m*t[i]+t[s[i]] for i in range(p))
            total += trace(word(indices))
        return w, F(total, n*d**(p+1-w))

    def exchanges(k):
        for left in permutations(range(k, 2*k)):
            for right in permutations(range(k)):
                yield left + right

    # Quadratic polynomial. The two degree-two pieces need not be orthogonal.
    moments = [F(1)] + [sum(wick(s)[1] for s in permutations(range(k)))
                        for k in range(1, 5)]
    coeff = (-beta, -alpha, 1)
    full = sum(coeff[i]*coeff[j]*moments[i+j]
               for i, j in product(range(3), repeat=2))
    mean = add(K, square(D), scale(D, -alpha), scale(eye(n), -beta))
    covariance = tau(mul(E, square(Q))) / d
    second = lower + 2*covariance
    fourth = sum(wick(s)[1] for s in exchanges(2))
    check(full == tr(square(mean)) + second + fourth)
    check(4*d*covariance**2 <= lower**2)

    # Cubic polynomial. Retain the degree-six terms with four cycles of pi.
    leaders = {s: wick(s)[1] for s in exchanges(3) if wick(s)[0] == 4}
    check(leaders == {(5, 4, 3, 2, 1, 0): tr(eta(eta(K))),
                      (4, 5, 3, 1, 2, 0): correction})
    print("m=%d n=%d d=%d  quadratic=%s  cubic crossing=%s" %
          (m, n, d, full, correction))
    return trace(square(mul(gamma(square(a)), gamma(a))))


def scalar_checks():
    for x, y in product((F(k, 4) for k in range(1, 13)), repeat=2):
        p, u, z = x*y, (x-y)**2, (x**4+y**4)/2
        check(z*(z+u+1)-2*p*(z+u) == (z-p)**2+u**2/2+u*z >= 0)
        for w, c in product(range(-2, 3), repeat=2):
            check(2*p*w**2 <= (w+(x-y)*c)**2+z*(w**2+c**2))


def signs(q):
    r = F(q-1, q)
    # Half diameter L=2 sqrt(r) for the normalized sum of q >= 2 signs.
    def f(v):
        return v**3 + 2*r*v*v - 3*r*r

    lo, hi = r, F(1)
    for step in range(80):
        mid = (lo+hi)/2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    unit = 10**8
    lower = int(lo*unit)
    upper = lower+1
    check(f(F(lower, unit)) < 0 < f(F(upper, unit)))
    check(F(upper, unit)**2 < r)
    print("q=%d  cubic upper bound in (0.%08d, 0.%08d)" % (q, lower, upper))


if __name__ == "__main__":
    a = ((1, 0, 0, 1), (0, 0, 0, 1), (0, 0, 0, -1), (1, 1, -1, 0))
    check(cubic(a, 2, 11, 1, 1) == -4)
    h = mat(6, lambda i, j: ((i+1)*(j+1) % 5)-2)
    check(cubic(h, 3, 101, -2, 3) > 0)
    scalar_checks()
    for q in (2, 3, 4):
        signs(q)
