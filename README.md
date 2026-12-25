# Parallel Query Depth for Smooth Convex Minimization on ℓₚ Balls and General Convex Bodies

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

December 23, 2026; expanded December 25, 2026

[PDF](main.pdf) · [LaTeX source](main.tex) · [Earlier public manuscript](https://doi.org/10.5281/zenodo.25548818)

The manuscript studies how many adaptive rounds of simultaneous queries are needed to minimize a convex function with an $L$-Lipschitz gradient on a known compact convex body of affine dimension $d$. Width $Q$ counts points queried per round. Local computation and operations on the known body are unrestricted. The objective is fixed before the private seed is drawn. We consider expected error and success probability at least $2/3$.

## Main results

At $\eta=\varepsilon/L=d^{-\alpha}$ for fixed $\alpha>0$ and sufficiently large fixed polynomial width, the depth is $d^{\theta+o(1)}$. Upper bounds use exact relative-interior gradients. Lower bounds allow joint values and gradients throughout the affine hull on globally smooth objectives.

| Geometry | Depth exponent $\theta$ |
| --- | --- |
| Unit $\ell_p$ ball, fixed $1\le p\le2$ | $\min\{\alpha/2,(\alpha+2-2/p)/3,1/2\}$ |
| Unit $\ell_p$ ball, fixed $2\le p\le\infty$ | $\min\{\alpha/(1+2/p),1/2\}$ |
| Probability simplex in $\ell_1$ | $\min\{\alpha/3,1/2\}$ |

**Simplex and one-norm ball.** For $0<\alpha<3/2$ the depth is $\Theta((d^\alpha\log d)^{1/3})$. For $1\le T\le d^{1/2-\xi}$ with fixed $0<\xi<1/4$ the error divided by $L$ is of order $\min\{T^{-2},\log(2d)/T^3\}$. For fixed $1<p<2$, the corresponding short-range order is $\min\{T^{-2},d^{2-2/p}/(T^3\log(2d))\}$. Section 11 gives separate estimates uniform as $p$ tends to one.

**Cube and general bodies.** On the cube the normalized error is $O(d/(T^3\log(2d)))$ at width polynomial in $d,T$. This gives $O(\sqrt d/(\log d)^{1/3})$ rounds at $\eta=d^{-1/2}$. The error bound extends to every known body of diameter at most one with global smoothness and global gradient queries. In the difference norm the simplex and cube attain the extreme exponents over all bodies. Every body has exponent $1/2$ for $\alpha\ge3/2$.

**Euclidean unit ball.** The minimax error is $(1+o(1))L/T^2$ as $T\to\infty$ with $T^2\log d=o(d)$. Under the global smoothness promise the limiting error for fixed $T$ is $L R_T$ for any polynomially bounded width. Section 16 gives the OptISTA recurrence and distinguishes consecutive budgets for $T=o((d/\log d)^{1/3})$. For one round and every $Q\ge2$ the improvement over $L/6$ is of order $L\min\{1,(\log Q)/d\}$ even with smoothness restricted to the ball. For this expectation statement the rules are jointly measurable in replies and seed.

**High precision.** One polynomial width independent of $\eta$ suffices for $O(\sqrt d\log^{3/2}(2d)\log(2d/\eta))$ rounds on any body in its difference norm for $0<\eta\le1$. For sufficiently large $d$, $Q\le d^a$, $U=\log(10^5(Q+1)d^3)$ and $\eta\le e^{-80U}$ the lower bound is $\Omega(\sqrt{d/U}\log(1/\eta))$. At fixed positive dimension the depth for arbitrary width is $\Theta_d(1+\log(1/\eta)/\log(1+Q))$. The fixed polynomial width upper bound also holds for continuous convex objectives of oscillation at most one with only interior values, taking $\eta$ as absolute tolerance.

**Exponential width.** On each body in its difference norm let $S=\log(1+Q)$. For fixed $\sigma,\xi>0$, if $S\ge\sigma d$ and $0<\eta\le d^{-1-\xi}$, the depth is $\Theta_{\sigma,\xi}(1+(d/S)\log(1/\eta))$. On the unit $\ell_p$ ball in its defining norm the matching range extends to $\eta\le d^{-(1+\xi)\max\{2/p-1,0\}}$, in particular to $\eta=1$ for all $2\le p\le\infty$. Theorem 4A gives separate estimates outside these ranges. Section 15 proves the upper bound by deterministic volume cuts using interior gradients. The existence proof for the sets of probes gives no efficient running-time guarantee.

At $Q=\lceil e^d\rceil$ and $\eta=1/d$ the cube needs order $\log d$ rounds, while a constant number suffices for the simplex and the one-norm ball. Proposition 15.7 gives the low-accuracy bound for polytopes with $O(d)$ vertices. For each fixed $\alpha>1$, at $\eta=d^{-\alpha}$ all these examples need order $\log d$ rounds at this width.

**Geometry of a batch.** Proposition 15.3 quantifies the best worst-case log volume decrease for arbitrary cuts through a batch. Its obstruction concerns a single round of half-space cuts. The lower bound against smooth optimization algorithms uses separate nested functions. Corollary 15.4 gives weak nets for convex ranges of mass $e^{-b}\le 1/10$. The logarithm of the minimum size has order $b+\sqrt{db}$ on the uniform sphere and for worst-case uniform volume. This does not extend by the proof to arbitrary discrete measures.

**Values.** For the polynomial-width exponents in Theorems 1 and 2 and the sharp simplex rate of Theorem 11, exact interior values suffice at a sufficiently large polynomial width. Section 4.1 uses $d+1$ values per table lookup. This does not preserve a prescribed small batch budget.

## Reproduction

Compile the manuscript with Tectonic and run the checks from this directory with Python 3.8 or later. The script uses only the standard library.

~~~sh
tectonic main.tex
python3 -I -B -W error verify.py
~~~

The [verification script](verify.py) tests selected finite cases with rational arithmetic, high-precision decimal arithmetic, numerical quadrature, explicit optimization and seeded examples. The width checks integrate piecewise polynomial densities of means on an interval and independently minimize one-dimensional proximal objectives for finite trees. They also check a planar cone integral, dyadic weights, scaled cube corners and empirical averages of vertices on a triangle. The proofs of concentration, minimax transfer, geometric existence and asymptotic rates are analytic.

A separate Lean 4 development for the earlier manuscript covers selected identities and conditional implications. The query-depth theorems, the volume argument and the nested adversary are proved analytically here. The earlier formalization does not certify Theorem 4A or the results derived in Section 15. No Lean package is required or included.

## License

[Creative Commons Attribution 4.0 International](LICENSE)
