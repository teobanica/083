"""Sharp lower bound for the cat. Integer checks of the character argument."""

from collections import Counter
from math import gcd


def check(k):
    n = 3**k
    q = n // 3
    units = [pow(2, j, n) for j in range(2*q)]
    log = {v: j for j, v in enumerate(units)}
    assert len(log) == 2*q
    # Compute C^(4m) modulo n^2 to allow cancellation in the first slope.
    a, b, e = 1, 0, 1
    u, S, B, D = [], [], [], []
    for m in range(q):
        x = b*pow(a+e+2, -1, n) % n
        u.append(x)
        if m:
            d = gcd(a-1, n)
            assert d == 3*gcd(m, q) and (1-e) % d == 0
            S.append(((1-e)//d)*pow((a-1)//d, -1, n) % n)
        else:
            S.append(1)
        # C^(4m+1) and -C^(4m).
        B.append((1-b-e)*pow(2*a+b-1, -1, n) % n)
        D.append(-(1+e)*pow(1+a, -1, n) % n)
        assert (S[m]*(1+5*x)-(1-5*x)) % n == 0
        assert (B[m]*(1+3*x)+2*x) % n == 0
        assert (D[m]*(1+x)+(1-x)) % n == 0
        a, b, e = (34*a+21*b) % n**2, (21*a+13*b) % n**2, (21*b+13*e) % n**2
    assert (a % n, b % n, e % n) == (1, 0, 1)
    assert sorted(u) == list(range(0, n, 3))

    # Last digit of the multiplicative phases at each conductor.
    for r in range(2, k+1):
        j = 3**(r-2)
        assert gcd(u[j], n) == 3**(r-1)
        for m in range(q):
            h = (m+j) % q
            assert (S[h] - S[m]*(1-10*u[j])) % 3**r == 0
            assert (D[h] - D[m]*(1-2*u[j])) % 3**r == 0
        for s in range(1, k-r+1):
            t = j*3**s
            residues = Counter()
            for m, x in enumerate(u):
                if gcd(x, n) == 3**s:
                    ratio = 1+(u[t]//3**s)*pow(x//3**s, -1, 3**r)
                    assert (B[(m+t) % q] - B[m]*ratio) % 3**(s+r) == 0
                    residues[(ratio-1)//3**(r-1) % 3] += 1
            assert residues == {1: n//3**(s+1), 2: n//3**(s+1)}

    # Three digits on the last conductor.
    j = 3**(k-4)
    for m, x in enumerate(u):
        assert (D[(m+j) % q] - D[m]*(1-2*u[j]*(1-4*x*x))) % n == 0
    assert Counter(x*x % 27 for x in u) == {0: q//3, 9: 2*q//3}

    # z=1 and a primitive character supported on the units. B vanishes
    # because every fiber on units is invariant under 1+n/3.
    assert log[1+q] in (2*q//3, 4*q//3)
    assert all(v*q % n == 0 for v in B)
    # Exact cancellation in triples of exponents differing by 2q/3.
    weights = Counter()
    for m in range(q):
        weights[log[S[m]]] += 3*gcd(m, q)
    weights[0] -= 2*n//3
    for counts in (weights, Counter(log[v] for v in D)):
        assert all(counts[j] == counts[(j+2*q//3) % (2*q)] for j in range(2*q))
    multiplicity = 1 + sum(2*3**i for i in range(k))
    assert multiplicity == n and 4*q*multiplicity == 2*(2*n//3)*n
    print("k=%d: slopes, cancellation, proportions, sharp eigenvalue 2/3 verified" % k)


if __name__ == "__main__":
    for power in range(6, 10):
        check(power)
