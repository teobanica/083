"""One-column Wishart contractions for the finite-field shear.

Use the symbols P = sum_j U^j / N and H = (N(U+U^-1)-2I)/N^2.
Both are self-adjoint contractions, H is exactly centered. All matrices
below have integer entries, with a common implicit denominator N^2 per
letter. No complex eigenvalues or floating point computations are needed.
"""
from fractions import Fraction
from itertools import permutations, product
from math import prod

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def cycles(s):
    left = set(range(len(s)))
    out = []
    while left:
        k = min(left)
        block = []
        while k in left:
            left.remove(k)
            block.append(k)
            k = s[k]
        out.append(block)
    return out


def matrix(n, coeff):
    """Integer combination of U^r, where (a,b) goes to (a,b)+r(a-b)(1,1)."""
    A = [[0] * (n*n) for _ in range(n*n)]
    for a, b, r in product(range(n), repeat=3):
        h = r*(a-b)
        A[((a+h) % n)*n + (b+h) % n][a*n+b] += coeff[r]
    return A


def multiply(A, B):
    cols = list(zip(*B))
    return [[sum(x*y for x, y in zip(row, col)) for col in cols] for row in A]


def transitions(n, A):
    # For fixed i,j,k there is at most one l with A[ij,kl] nonzero.
    out = {}
    for i, j, k, l in product(range(n), repeat=4):
        x = A[i*n+j][k*n+l]
        if x:
            assert (i, j, k) not in out
            out[i, j, k] = l, x
    return out


def contraction(n, tables, sigma):
    """Sum over i and trace around the j-loop for this Wick permutation."""
    total = 0
    for i in product(range(n), repeat=len(sigma)):
        for start in range(n):
            j, weight = start, 1
            for r, k in enumerate(sigma):
                j, x = tables[r].get((i[r], j, i[k]), (0, 0))
                if not x:
                    break
                weight *= x
            else:
                if j == start:
                    total += weight
    return total


def check(n, degree):
    # Integer numerators for P and H, in that order.
    letters = [matrix(n, [n]*n), matrix(n, [-2, n]+[0]*(n-3)+[n])]
    tabs = [transitions(n, A) for A in letters]
    traces = {}
    fourier = [1]+[0]*(n-1)
    for p in range(1, degree+1):
        # Independent trace calculation: n fixed points and n-1 regular orbits.
        fourier = [n*(fourier[k-1]+fourier[(k+1) % n])-2*fourier[k]
                   for k in range(n)]
        for j in range(p+1):
            # j copies of H, p-j copies of P. P^2=P and PH=(2n-2)P/n^2.
            A = letters[0] if j < p else letters[1]
            for k in range(1, p):
                A = multiply(A, letters[int(k >= p-j)])
            if j < p:
                target = (2*n-1)*(n*n)**(p-j)*(2*n-2)**j
            else:
                target = n*(n-1)*fourier[0]+n*(2*n-2)**p
            for a, b in product(range(n), repeat=2):
                v = sum(A[i*n+a][i*n+b] for i in range(n))
                assert n*v == (a == b)*target
            traces[p, j] = Fraction(target, n**(2*p+2))
    assert traces[1, 1] == 0
    tests = corrections = 0
    for p in range(1, degree+1):
        for word in sorted({(0,)*p, (1,)*p, tuple(i % 2 for i in range(p))}):
            for s in permutations(range(p)):
                blocks = cycles(s)
                pi = [0]*p
                for i, k in enumerate(s):
                    pi[k] = (i+1) % p
                defect = p+1-len(blocks)-len(cycles(pi))
                assert defect >= 0 and defect % 2 == 0
                raw = contraction(n, [tabs[a] for a in word], s)
                for d in (2, n+1):
                    t = Fraction(n, d)
                    assert all(t*abs(x) <= 1 for x in traces.values())
                    value = Fraction(raw, n**(2*p+1)*d**(defect+len(blocks)))
                    if not defect:
                        want = prod(t*traces[len(b), sum(word[i] for i in b)] for b in blocks)
                        assert value == want
                    else:
                        # Each interior transposed position costs at most 2 sqrt(d).
                        assert abs(value)*d <= 2**(p-2)
                        if s == (2, 0, 1) and word == (0, 0, 0):
                            # N P^Gamma splits into N copies of J-S+N E_00,
                            # where J is all ones and S sends x to -x.
                            assert value == Fraction(2*n**3-1, n**3*d**3)
                        corrections += (value != 0)
                    tests += 1
    assert corrections > 0
    print("N=%d: %d Wick terms, %d nonzero positive-genus terms." %
          (n, tests, corrections))


if __name__ == "__main__":
    for N, length in [(3, 5), (5, 4), (7, 4)]:
        check(N, length)
