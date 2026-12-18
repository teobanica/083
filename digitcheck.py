"""Finite exact checks for the two sets of cat digits. Python 3.9+, no packages."""
from collections import Counter
from itertools import product
from math import gcd

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def powers(n):
    a, b, e = 1, 0, 1
    for _ in range(4*n//3):
        yield (a, b, e)
        a, b, e = (2*a+b) % n, (a+b) % n, (b+e) % n
    assert (a, b, e) == (1, 0, 1)


def form(x, y, xi, eta):
    return x*xi + 2*x*eta + 2*y*xi - y*eta


def phase_check(n, q):
    # A position or a frequency with a unit coordinate can only return
    # modulo n/q under a multiple of the exponent Q/q.
    h, step = n//q, 4*n//(3*q)
    assert h % q == 0
    for j, (a, b, e) in enumerate(powers(n)):
        if j == step:
            c = (a-1)//h
            assert gcd(c, q) == 1
            assert (a, b, e) == ((1+h*c) % n, 2*h*c % n, (1-h*c) % n)
        if j % step:
            shared = gcd(a-1, b, e-1, h)
            assert shared < h
            det = (a-1)*(e-1)-b*b
            assert det % (shared**2) == 0 and (det//(shared**2)) % 3
        else:
            assert (a % h, b % h, e % h) == (1, 0, 1)
    # Check the trace sum for unit y by counting all returning positions.
    if n <= 81:
        for j, (a, b, e) in enumerate(powers(n)):
            count = sum(((a-1)*x+b*y) % h == (b*x+(e-1)*y) % h == 0
                        for x, y in product(range(h), repeat=2) if y % 3)
            assert count == (2*h*h//3 if j % step == 0 else 0)


def negative_five(q, r):
    # A label chosen by the test projection has -5 y eta = alpha.
    # Count the matches with H = alpha without factoring the equation.
    counts = Counter()
    for x, y, xi, eta in product(range(q), repeat=4):
        if y % 3:
            alpha = -5*y*eta % q
            if form(x, y, xi, eta) % q == alpha:
                counts[alpha] += 1
    assert len(counts) == q
    assert set(counts.values()) == {(2*q//3)*(q+2*r*q//3)}


def bad_labels(q):
    # Discard the common power beta of three. Enumerate the two return
    # constraints separately and restore beta before grouping by H.
    weighted = {q0: Counter() for q0 in (3, 9) if q0 < q}
    beta = 1
    while beta < q:
        m = q//beta
        counts = Counter()
        for j, (a, b, e) in enumerate(powers(m)):
            if not j:
                continue
            g = gcd(a-1, e-1, m)
            width = m//g
            counts[width] += 1
            assert b % g == 0
            assert (((a-1)//g)*((e-1)//g) - (b//g)**2) % 3
            primal = [(x, y, (b*x+(e-1)*y) % m)
                      for x, y in product(range(m), repeat=2)
                      if ((a-1)*x+b*y) % m == 0]
            dual = [(xi, eta, ((a-1)*eta-b*xi) % m)
                    for xi, eta in product(range(m), repeat=2)
                    if ((e-1)*xi-b*eta) % m == 0]
            assert len(primal) == len(dual) == m*g
            hits = Counter()
            for (x, y, dy), (xi, eta, de) in product(primal, dual):
                if gcd(3, x, y, xi, eta) == 3:
                    continue
                alpha = beta*beta*form(x, y, xi, eta) % q
                hits[alpha] += 1
                for q0, mass in weighted.items():
                    if (beta*dy) % q0 or (beta*de) % q0:
                        assert width*q0 > q
                        mass[alpha] += beta
            assert max(hits.values())*width**2*q <= 2*m**4*beta**2
        assert all(count <= 2*width for width, count in counts.items())
        beta *= 3
    for q0, mass in weighted.items():
        # Repeated visits were counted with multiplicity, giving an upper bound.
        assert max(mass.values()) <= 3*q0*q*q


if __name__ == "__main__":
    for r in (1, 2, 3):
        q = 3**r
        for n in (q*q, 3*q*q):
            phase_check(n, q)
        negative_five(q, r)
        bad_labels(q)
        print(f"q={q}: phase, returns and multiplicities passed")
