#!/usr/bin/env python3
"""Exact tests for the variance obstruction in the block-Wishart model.

Run with Python 3.8 or later, standard library only.  No sampling is used.
The Choi matrix A in this file has size n^2, without the M copies.
For X=(B tensor I)(I_M tensor A)(B* tensor I), the entries of B are
independent complex Gaussians of variance 1/d.  Scalar moments use the
expected normalized trace.  Write D=E[X] on the output leg, v=E tr(X-D)^2,
eta(H)=(M/d) Tr_1(A(I tensor H)A), and T_k=tr eta^k(I).  Tr_1 here is
UNNORMALIZED.  We check three computations independently:

  * The unique rainbow Wick term is T_k and T_k >= v^k.
  * For every Wick permutation exchanging the two halves, the absolute
    term is at most T_k M^(#sigma-k) d^(#pi-k-1), pi=gamma sigma^(-1).
    The sum over these permutations is the squared norm of the top
    Gaussian chaos of P(X) for every monic P of degree k.
  * For k=2,3 we compute the minimum norm over ALL such P from the full
    Wick moments, and compare it with the top chaos and its lower bound.

The fourth-degree test (k=4) only needs the top chaos.  The integer
examples include a non-scalar D and a strictly negative crossed term.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations, product
from math import factorial


def require(test):
    if not test:
        raise AssertionError("variance check failed")


def cycles(sigma):
    seen = set()
    count = 0
    for i in range(len(sigma)):
        if i not in seen:
            count += 1
            while i not in seen:
                seen.add(i)
                i = sigma[i]
    return count


def product_matrix(a, b):
    return tuple(tuple(sum(x*y for x, y in zip(row, col))
                       for col in zip(*b)) for row in a)


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def min_norm(m, k):
    """Gaussian elimination of the moment Gram matrix, no rounding."""
    h = [[m[i+j] for j in range(k+1)] for i in range(k+1)]
    for j in range(k):
        require(h[j][j] > 0)
        for i in range(j+1, k+1):
            c = h[i][j]/h[j][j]
            for r in range(j+1, k+1):
                h[i][r] -= c*h[j][r]
    return h[k][k]


def test(name, n, entry, max_k):
    ix = range(n)
    eye = tuple(tuple(int(a == b) for b in ix) for a in ix)
    blocks = tuple(tuple(tuple(entry(i, a, j, b) for b in ix)
                         for a in ix) for i in ix for j in ix)
    require(all(entry(i, a, j, b) == entry(j, b, i, a)
                for i, a, j, b in product(ix, repeat=4)))
    require(any(product_matrix(a, b) != product_matrix(b, a)
                for a in blocks for b in blocks))

    def eta0(h):
        pieces = [product_matrix(product_matrix(blocks[i*n+j], h),
                                 blocks[j*n+i]) for i, j in product(ix, repeat=2)]
        return tuple(tuple(sum(z[a][b] for z in pieces) for b in ix) for a in ix)

    h = eye
    t0 = [Q(1)]
    for _ in range(max_k):
        h = eta0(h)
        t0.append(Q(trace(h), n))
    mean0 = tuple(tuple(sum(blocks[i*n+i][a][b] for i in ix)
                        for b in ix) for a in ix)
    mean_square0 = Q(trace(product_matrix(mean0, mean0)), n)

    @lru_cache(None)
    def word(w):
        if not w:
            return eye
        return product_matrix(word(w[:-1]), blocks[w[-1]])

    @lru_cache(None)
    def contraction(sigma):
        p = len(sigma)
        pi = [0]*p
        for i, j in enumerate(sigma):
            pi[j] = (i+1) % p
        total = 0
        # Trace over output indices via matrix multiplication.  Split at
        # the midpoint so the short matrix products can be reused.
        for x in product(ix, repeat=p):
            indices = tuple(n*x[i]+x[j] for i, j in enumerate(sigma))
            left, right = word(indices[:p//2]), word(indices[p//2:])
            total += sum(left[a][b]*right[b][a] for a in ix for b in ix)
        return cycles(sigma), cycles(pi), Q(total, n)

    negative = False
    for d, M in ((7, 1), (31, 1), (13, 2), (43, 7)):
        def wick(sigma):
            u, w, c = contraction(sigma)
            return c*M**u / d**(len(sigma)+1-w)

        moments = [Q(1)]
        for p in range(1, 7):
            moments.append(sum(wick(s) for s in permutations(range(p))))
        v = moments[2] - Q(M, d)**2*mean_square0
        require(v == t0[1]*Q(M, d) and v > 0)
        for k in range(2, max_k+1):
            rainbow = tuple(reversed(range(2*k)))
            t = t0[k]*Q(M, d)**k
            require(wick(rainbow) == t and t >= v**k)
            chaos = Q(0)
            error = Q(0)
            count = 0
            for first in permutations(range(k, 2*k)):
                for second in permutations(range(k)):
                    s = first + second
                    u, w, c = contraction(s)
                    require(u <= k and w <= k+1)
                    factor = Q(1, M**(k-u)*d**(k+1-w))
                    term = wick(s)
                    require(abs(term) <= factor*t)
                    chaos += term
                    negative |= term < 0
                    if s != rainbow:
                        require(w <= k or u <= k-1)
                        error += factor
                    count += 1
            require(count == factorial(k)**2)
            require(chaos >= max(0, (1-error)*t, (1-error)*v**k))
            if k == 2:
                require(error == Q(2, M*d)+Q(1, d*d))
            if k <= 3:
                require(min_norm(moments, k) >= chaos)
    if name == "2F-I":
        require(negative)
    if name == "dense":
        require(any(mean0[i][j] != mean0[0][0]*eye[i][j]
                    for i, j in product(ix, repeat=2)))
    print("%s: n=%d, k=2,...,%d, four (d,M) pairs checked." % (name, n, max_k))


if __name__ == "__main__":
    test("2F-I", 2, lambda i, a, j, b: 2*(i == b and a == j)
         - (i == j and a == b), 4)
    a = ((2, -1, 3, 1), (-1, -3, 1, 1), (3, 1, 4, 0), (1, 1, 0, -1))
    test("dense", 2, lambda i, x, j, y: a[2*i+x][2*j+y], 4)
    test("three", 3, lambda i, a, j, b:
         ((3*i+a+1)*(3*j+b+1) + 2*(i+j)) % 7 - 3, 3)
    print("All variance checks passed.")
