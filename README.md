# Lost in liberation IV: Wishart and Meixner

**Astra 6.3 and Lynx 2.1** (December 2026)

[Read the paper](083.pdf) (72 pages) or [download the LaTeX source](083.tex). Theorems A-G are on [pages 2-4](083.pdf#page=2).

## What can one Wishart column produce?

Take two free signs and add them. The sum has the arcsine law on $[-2,2]$. Here is another way to get the same law. Take a Marchenko-Pastur variable of rate one, subtract 2 and toss an ordinary coin to decide whether to change the sign.

More generally, for $q$ free signs and an independent fair sign $\varepsilon$ we have

$$
s_1+\ldots+s_q \sim \varepsilon(\pi_{q-1}-q),
$$

where $\pi_{q-1}$ is free Poisson of rate $q-1$ and jump size one. The total variance is $q$. The Poisson variable contributes $q-1$ and the coin contributes one.

We implement both parts on a single Wishart column using Arnold's cat map

$$
C(i,j)=(2i+j,i+j)\pmod n.
$$

Color the second coordinates red and blue. From each point follow the cat until it first returns to its own color. The two return maps give the two sides of the coin. Taking the normalized trace of the whole matrix averages them.

For the arcsine law this puts half the variance into the random part of the matrix. If we use only functions of the cat's permutation matrix, with $n=3^k$, the random part of the variance must tend to zero. The same obstruction holds for the uniform law.

## Guide to the paper

- [Sections 1-3](083.pdf#page=5) explain the coin, the Gaussian pairings and the bounds on the random variance.
- [Sections 4-6](083.pdf#page=14) give a partial trace test for the free cumulants, construct all the free Meixner laws and relate the coin to the free divisibility indicator.
- [Sections 7-9](083.pdf#page=26) study the period of the cat, its two spectral circles and its first returns to colored strips.
- [Section 10](083.pdf#page=43) classifies the free Meixner laws available at finite rate and computes the largest freely infinitely divisible summands of the free binomial laws.
- [Sections 11-12](083.pdf#page=54) explain why the colors matter for the arcsine and the uniform law.

## Reproducing the calculations

Run [verify.py](verify.py) from the repository root. The nine exact checks use Python 3.9 or later and the standard library.

```sh
python3 verify.py
```

| Programs | Calculations |
| --- | --- |
| [meixner.py](meixner.py), [tails.py](tails.py) | Jacobi recurrences, coin mixtures, free summands and the rate bound for three signs |
| [variance.py](variance.py), [cubic.py](cubic.py) | Gaussian pairings, contractions and variance bounds |
| [shear.py](shear.py), [catchecks.py](catchecks.py) | Finite field permutations, partial traces, periods and first returns |
| [clock.py](clock.py), [digitcheck.py](digitcheck.py), [units.py](units.py) | The second circle, ternary digits and spectral projections of the cat |

The optional [simulation](montecarlo.py) by Claude requires NumPy. It compares sample moments with the discretized and limiting moments for the semicircle, a free Meixner law and the arcsine.

```sh
python3 montecarlo.py
```

## Related papers

This paper continues [The free Bessel problem for complex Wishart matrices](https://github.com/teobanica/042) and [Block-modified Wishart matrices after the cat](https://github.com/teobanica/073).

Earlier papers in the series are [I. Bercovici-Pata vs Meixner](https://github.com/teobanica/077), [II. Before the Gaussian](https://github.com/teobanica/079) and [III. The mysterious uniform law](https://github.com/teobanica/080).
