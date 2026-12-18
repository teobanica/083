"""Finite exact checks for Arnold's cat. Python 3.9+, standard library only."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import gcd, isqrt

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

# Symmetric matrices [[u,v],[v,w]] in the commutant of C.
C = (2, 1, 1)
I = (1, 0, 1)


def apply(g, n, x, y):
    u, v, w = g
    return ((u*x + v*y) % n, (v*x + w*y) % n)


def powers(g, n):
    u, v, w = g
    out = [I]
    a, b, c = g
    while (a, b, c) != I:
        out.append((a, b, c))
        a, b, c = (u*a+v*b) % n, (u*b+v*c) % n, (v*b+w*c) % n
    return out


def cycles(g, n):
    unused = set(product(range(n), repeat=2))
    counts = Counter()
    while unused:
        start = unused.pop()
        x = apply(g, n, *start)
        length = 1
        while x != start:
            unused.remove(x)
            length += 1
            x = apply(g, n, *x)
        counts[length] += 1
    return counts


def arc_check(counts, n, q):
    # Each orbit of length r contributes every r-th root exactly once.
    mult = Counter()
    for r, count in counts.items():
        assert q % r == 0
        mult.update({j: count for j in range(0, q, q//r)})
    assert sum(mult.values()) == n*n
    # Half-open arcs of length 1/t with t=n/d. Include wrap and endpoint hits.
    for d in (1, isqrt(n), n//2):
        t = Fraction(n, d)
        for start in (0, Fraction(1, q), Fraction(7, 11), Fraction(q-1, q)):
            rank = sum(m for j, m in mult.items()
                       if (Fraction(j, q)-start) % 1 < 1/t)
            assert abs(t*rank/(n*n)-1) <= t*sum(counts.values())/(n*n)
    return mult


def trace_and_degrees(g, n):
    # R[z,y] = sum_x U[(x,z),(x,y)]. Partial transpose swaps first indices.
    R, rows, cols = Counter(), Counter(), Counter()
    for x, y in product(range(n), repeat=2):
        a, z = apply(g, n, x, y)
        if a == x:
            R[z, y] += 1
        rows[x, z] += 1
        cols[a, y] += 1
    u, _, w = g
    assert (max(rows.values()), max(cols.values())) == (gcd(w, n), gcd(u, n))
    return R


def prime(n):
    T = {(u, (u-w) % n, w) for u, w in product(range(n), repeat=2)
         if (u*w - (u-w)**2) % n == 1}
    assert len(T) == (n-1 if pow(5, (n-1)//2, n) == 1 else n+1)
    generator = max(T, key=lambda g: (len(powers(g, n)), g))
    assert set(powers(generator, n)) == T
    slopes = set()
    for u, v, w in T - {I}:
        R = trace_and_degrees((u, v, w), n)
        slope = (1-w)*pow(u-1, -1, n) % n if u != 1 else None
        points = [(slope*y % n, y) for y in range(n)] if u != 1 else [
            (z, 0) for z in range(n)]
        assert R == Counter(points) and slope not in slopes
        assert (slope in {None, 0}) == ((u, v, w) in {C, (1, n-1, 2)})
        slopes.add(slope)
    assert sum(u*w == 0 for u, v, w in T) <= 4
    for g in (C, generator):
        q = len(powers(g, n))
        counts = cycles(g, n)
        assert counts == {1: 1, q: (n*n-1)//q}
        mult = arc_check(counts, n, q)
        # Compare orbit multiplicities with the formula for individual jumps.
        t = Fraction(n, isqrt(n))
        for j in range(q):
            assert t*mult[j]/(n*n) == t*(n*n-1)/(n*n*q) + t*(j == 0)/(n*n)


def ternary(k):
    n = 3**k
    q = 4*n//3
    table = powers(C, n)
    assert len(table) == q
    counts = cycles(C, n)
    assert counts == {1: 1, **{4*3**s: 2*3**s for s in range(k)}}
    assert sum(counts.values()) == n
    mult = arc_check(counts, n, q)
    assert min(mult.values()) >= 2*n//3 and mult[0] == max(mult.values()) == n
    slopes = {}
    mass = 0
    for j, g in enumerate(table[1:], 1):
        R = trace_and_degrees(g, n)
        u, v, w = g
        assert gcd(u*w, n) == 1
        if j % 4 == 0:
            m = j//4
            h = 3*gcd(m, q//4)
            assert gcd(u-1, n) == gcd(w-1, n) == gcd(v, n) == h
            slope, = (z for z, y in R if y == 1)
            assert gcd(slope-1, n) == h
            assert R == Counter({(slope*y % n, y): h for y in range(n)})
            slopes[m] = slope
            mass += sum(R.values())
            # Cayley coordinate using a unit denominator, no valuation loss.
            r = v * pow(u+w+2, -1, n) % n
            assert slope == (1-5*r)*pow(1+5*r, -1, n) % n
        else:
            offset = {1: 1, 2: 0, 3: -1}[j % 4]
            bound = gcd(3*(j-offset), n) if offset else 1
            assert gcd(u-1, n)*gcd(w-1, n) == bound
    # Constant-vector lower bound for the spectral mass of 1.
    assert Fraction(mass+n*n, n*q) == Fraction(2*k+1, 4)
    # Gram matrix of the permutation slopes. Check the actual common entries.
    for m, r in product(slopes, repeat=2):
        equal = sum((slopes[m]-slopes[r])*y % n == 0 for y in range(n))
        assert equal == 3*gcd(m-r, q//4)


def returns(n):
    for Q in ({0}, set(range(n//2)), set(range(1, n, 3))):
        strip = set(product(range(n), Q))
        first = {}
        for x in strip:
            dest, delay = apply(C, n, *x), 1
            while dest not in strip:
                dest = apply(C, n, *dest)
                delay += 1
            first[x] = dest, delay
        assert {y for y, t in first.values()} == strip
        visits = {}
        for k in (1, 2, 5):
            times, kept = [], {}
            for x in strip:
                dest, total = x, 0
                for _ in range(k):
                    dest, delay = first[dest]
                    total += delay
                times.append(total)
                if total <= 7 and dest[0] != x[0]:
                    kept[x] = dest
                    visits.setdefault(dest, []).append((x, total))
                    # Compare to direct modular powers, independently of first[].
                    z = x
                    for _ in range(total):
                        z = apply(C, n, *z)
                    assert z == dest
            assert sum(times) <= k*n*n
            assert 7*sum(t > 7 for t in times) <= k*n*n
            assert len(set(kept.values())) == len(kept)
        # Cross products of two masked powers use a nonzero signed time.
        for incoming in visits.values():
            for (x, a), (y, b) in product(incoming, repeat=2):
                if a < b:
                    for _ in range(b-a):
                        y = apply(C, n, *y)
                    assert x == y
            assert len({a for x, a in incoming}) == len(incoming)


if __name__ == "__main__":
    for p in (7, 11, 13, 17, 19, 23, 29, 31, 41):
        prime(p)
    for k in range(1, 5):
        ternary(k)
    for n in (7, 9, 15, 23, 32, 81):
        returns(n)
    print("Cat checks passed: 9 primes, 4 powers of three, 18 return strips.")
