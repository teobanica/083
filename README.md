# Lost in liberation IV: Wishart and Meixner

Run the nine exact checks with Python 3.9 or later.

    python3 verify.py

The exact checks use only the standard library and no random samples.

- meixner.py compares the Jacobi recurrence, the ordinary coin and the Narayana formula for free Poisson moments. It checks 105 mixtures through degree 16, computes moments from the semicircular cumulant measures, and tests the three images of the centered exponential.
- shear.py computes 1,308 Wick terms for selected words in two functions of the finite-field permutation, for primes 3, 5 and 7. It checks the partial traces, the noncrossing terms and a bound on the crossing terms.
- variance.py computes top Gaussian chaos terms through degree eight in the matrix variable, checks the contraction bounds and compares with full moments through degree six for three examples.
- catchecks.py verifies the prime field and ternary arithmetic, multiplicities and moving arc counts, followed by 18 tests of the strip returns.
- clock.py tests the second circle on the output leg, the four cat covariance maps and the distribution of the residues used in the proof with Poisson jumps.
- cubic.py recovers the full norm of a quadratic polynomial by Gaussian degree and by the Wick formula independently. It checks the signed cubic contraction and the three bounds for sums of free signs.
- digitcheck.py verifies the two sets of phase labels, the first coordinate returns and the conditional phase counts for the arcsine obstruction.
- units.py checks the three multipliers, character cancellations and the sharp eigenvalue in the operator bound at powers 6 through 9 of 3.
- tails.py checks the common Jacobi tail construction through order 12 for discrete input laws, the maximal free summand variances for free signs, and the lower bound on rates for mixtures in Proposition 10.6.

These are finite checks. The limiting statements and the positive interval representation are proved in the paper.

## Optional simulation

Claude's independent simulation from the referee report is included as montecarlo.py. It requires NumPy and is separate from the exact checks. Run it with

    python3 montecarlo.py

It compares sample moments with moments obtained from the discretized cumulants and with their limits for the semicircle, a free Meixner law and the arcsine. At n = 211 and d = 8 the program takes two samples. The example illustrates the discretization error in Section 5. Sampling is not used in any proof.
