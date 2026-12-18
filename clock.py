"""Exact checks for the second output circle and the Poisson construction."""
from collections import Counter
from itertools import product
from math import gcd
from catchecks import C, powers, apply

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def output_circle(l, k):
    n, q = 3**l, 3**k
    h = n // q
    assert h*h % n == 0
    orbit = powers(C, n)
    v = orbit[4*h//3]
    a, b, e = (v[0]-1)//h, v[1]//h, (v[2]-1)//h
    multiplier = (1+h*(e-b*b*pow(a, -1, q))) % n
    assert gcd(multiplier-1, n) == h and pow(multiplier, q, n) == 1
    for j in range(q):
        m = orbit[4*h*j//3]
        assert m == ((1+j*h*a) % n, j*h*b % n, (1+j*h*e) % n)
        fixed = Counter()
        for x, y in product(range(n), repeat=2):
            z, w = apply(m, n, x, y)
            if z == x:
                fixed[y, w] += 1
        assert fixed == Counter({(y, pow(multiplier, j, n)*y % n):
                                 h*gcd(q, j) for y in range(n)})


def pulse(k):
    q = 3**k
    orbit = powers(C, q)
    assert len(orbit) == 4*q//3
    for j in range(4):
        counts = Counter(a*b % q for a, b, _ in orbit[j::4])
        assert len(counts) == q//3
        assert set(counts.values()) == {1}
        assert len({x % 3 for x in counts}) == 1


def covariance(n):
    # All entries of the unnormalized partial traces on matrix units e_uv.
    inv = (1, n-1, 2)
    for left, right in product((C, inv), repeat=2):
        result = Counter()
        for x, y, u in product(range(n), repeat=3):
            s, v = apply(right, n, x, y)
            r, z = apply(left, n, s, u)
            if r == x:
                result[z, y, u, v] += 1
        if left != right:
            assert result == Counter({(y, y, u, u): 1 for y, u in
                                      product(range(n), repeat=2)})
        elif left == C:
            assert result == Counter({(z, y, (3*z+y) % n, -z % n): 1
                                      for z, y in product(range(n), repeat=2)})
        else:
            assert result == Counter({(y, z, -z % n, (3*z+y) % n): 1
                                      for z, y in product(range(n), repeat=2)})


if __name__ == "__main__":
    for l in range(2, 6):
        for k in range(1, l//2 + 1):
            output_circle(l, k)
    for k in range(1, 10):
        pulse(k)
    for n in (3, 5, 6, 9, 13, 27):
        covariance(n)
    print("Output circle, covariance, and Poisson residue checks passed.")
