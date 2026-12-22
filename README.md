# Smooth Parallel Convex Minimization on ℓₚ Balls and Every Known Convex Body

**Authors:** Qian Peng (corresponding author, `qianpeng@student.unimelb.edu.au`) and Peiwei Wu

## Overview

This repository contains the manuscript (`main.tex`, `main.pdf`) and standalone Python 3 verification suite (`verify.py`) for *Smooth Parallel Convex Minimization on $\ell_p$ Balls and Every Known Convex Body*.

### Main Results

Let $K \subset \mathbb{R}^d$ be a known compact convex body of affine dimension $d$, and consider minimizing a continuous convex function $f: K \to \mathbb{R}$ with $L$-Lipschitz gradient in the parallel exact relative-interior gradient oracle model at dimensionless accuracy $\eta = \varepsilon/L$.

1. **Exact Dimension-Accuracy Exponents, Logarithm-Free Rates, and Transition Lower Bounds on $\ell_p$ Balls and the Simplex (Theorems 1, 5, 6, 7, 8, 9):** At $\eta = d^{-\alpha}$ ($\alpha > 0$) with sufficiently large polynomial batch width $Q = \operatorname{poly}(d, 1/\eta)$ (upper bounds, in the parallel query-depth model with unbounded local computation) and any fixed polynomial width $Q \le d^a$ (lower bounds for $d \ge d_0(a)$, allowing arbitrary global joint value-and-gradient queries):
   - **$B_p^d$ ($1 \le p \le 2$):** $\widetilde{\Theta}\bigl(\min\{\eta^{-1/2},\, (d^{2-2/p}/\eta)^{1/3},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha/2,\, (\alpha + 2 - 2/p)/3,\, 1/2\}$, with critical threshold $\alpha_c(p) = \max(1, 2/p - 1/2)$. Absolute constants remain completely uniform as $p \to 1^+$: Theorem 7 achieves $O(\log^4(2dT)/T^3)$ in $O(T\log^4(2dT))$ rounds for $1 < p \le 1 + 1/\log(2d)$, combining with Theorem 6 to yield $O(\log^{11}(2dT) D_p^2 / T^3)$ uniformly across $1 < p \le 2$.
   - **$B_p^d$ ($2 \le p < \infty$):** $\widetilde{\Theta}\bigl(\min\{\eta^{-p/(p+2)},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha p/(p+2),\, 1/2\}$, threshold $\alpha_c(p) = 1/2 + 1/p$. Theorem 8(1) uses an asymmetric ordered maximum $D_\gamma$ to remove the logarithmic loss across all $2 \le p \le \infty$, proving exact $c N^{-1-2/p}$ in the short range ($d \ge C N^2 \log(2N(Q+1))$, covering $N \lesssim \sqrt{d/\log d}$ at polynomial width) and matching sequential acceleration up to absolute constants for every fixed $2 \le p < \infty$ and fixed $\alpha < \alpha_c(p)$.
   - **$B_\infty^d$ ($p = \infty$):** $\Theta(R^{-1})$ throughout the short range $R \lesssim \sqrt{d/\log d}$ (no $\log$ loss via Theorem 8(1)), $\widetilde{\Theta}(\min\{\eta^{-1}, \sqrt{d}\})$ overall, exponent $\min\{\alpha, 1/2\}$, threshold $\alpha_c(\infty) = 1/2$.
   - **Probability simplex $\Delta_{d+1}$ and $B_1^d$:** $\widetilde{\Theta}\bigl(\min\{\eta^{-1/3},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha/3,\, 1/2\}$, threshold $\alpha_c = 3/2$. Theorem 5 delivers $\widetilde{O}(R^{-3})$ error in $R$ actual adaptive rounds (surpassing the classical deterministic sequential $\widetilde{\Theta}(R^{-2})$ benchmark), while Theorem 9 proves a matching logarithm-free $\Omega(R^{-3})$ lower bound for all fixed powers $R = d^\theta$ ($0 < \theta < 1/2$) via guarded predictable multiplicative weights and projected sign slopes.
   - **Universal One-Sided Transition Lower Bounds (Theorem 8(2) & Corollary 12.1):** For *every* fixed $p \in [1, \infty]$ and $\Delta_{d+1}$ ($Q \le d^a$, $d \ge d_0(a)$), saturation at $\alpha_c(p)$ is sharp in exponent and the parallel depth is at least $\Omega(\sqrt{d/\log d}\,\log\log d)$ at $\alpha = \alpha_c(p)$ and at least $\Omega(\sqrt{d\log d})$ for every fixed $\alpha > \alpha_c(p)$ (in particular, Euclidean depth is $\Theta(d^{2/5})$ at $\alpha = 4/5$ and $\Omega(\sqrt{d\log d})$ for fixed $\alpha > 1$, refuting any $\widetilde{O}(d^{1/3})$ ceiling).
2. **Universal Envelopes over All Known Convex Bodies (Theorem 2):** Measuring displacements in the affine-invariant difference norm $D = K - K$, every compact convex body requires $\widetilde{\Omega}(\min\{\eta^{-1/3}, \sqrt{d}\})$ rounds and admits $\widetilde{O}(\min\{\eta^{-1}, \sqrt{d}\})$ rounds. Both envelopes are sharp in powers (attained on simplices and hypercubes), collapsing uniformly to exponent $1/2$ on every body for all $\alpha \ge 3/2$.
3. **Arbitrarily High Precision at Fixed Polynomial Width (Theorems 3 & 4, Corollary 10.4):** Refuting the smooth high-probability linear-in-$d$ lower-bound conjecture of Diakonikolas–Guzmán (*COLT* 2019, §4) on every convex body, we prove an unconditional lower bound $\Omega(\sqrt{d/U}\,\log(1/\eta))$ for all $\eta \le \exp(-80 U)$ (where $U = \log(10^5(Q+1)d^3)$) with no upper restriction on $\log(1/\eta)$, and a matching fixed-width upper bound $O(\sqrt{d}\log^{5/2}(2d)[1 + \log_+(1/\eta)/\log(2d)])$ with a single polynomial batch width $Q_0(d)$ independent of $\eta$ (extending directly to randomized, values-only minimization on Nemirovski's continuous bounded-range cube objective class).

## Verification

The standalone verification script `verify.py` uses only the Python 3 standard library (`math`, `random`, `fractions`, `itertools`) and runs deterministically in isolated mode:

```bash
python3 -I -B -W error verify.py
```

It executes 11 finite verification suites (78,397 deterministic checks, 0 failures) testing selected analytical identities, algebraic inequalities, edge cases, and finite-dimensional instances across Sections 1–13 (including numerical KKT bisection exclusion and disjoint-block curvature, dense orthogonal barriers and simplex pullbacks, simplex $T^{-3}$ truncated-sum Poisson-perspective derivatives and strict Jensen gaps, feasible small-$p$ guards and perturbed Proposition 2.2 trajectories, Gaussian-frame trace-exponential, restoration-law, and deterministic quadrature checks of nonflat value/gradient/Hessian + quadratic-plus-projector estimators, nested-level superpolynomial-precision margins, one-sided perspective quadrature against cliff walls and affine minorants, phase-diagram thresholds $\alpha_c(p)$, uniform $p \to 1^+$ cone-slack, affine Poisson mean-shift, and exact weighted jump-price bounds including `C = 0` edge cases, ordered-maximum $D_\gamma$ suffix omission, two-branch dense/sparse multi-group comparisons, and correlated reused-block projections, and Section 13 global-freeze active-weight and unmasked ordered-maximum exact-tie full-gradient checks). These scripts serve as sanity and falsification tests on finite instances and do not replace the analytical proofs of asymptotic tail bounds, minimax quantifiers, or full algorithms. No formal proof-assistant verification is claimed.

## Building the Manuscript

Compile `main.tex` with Tectonic (0 warnings, 66 pages):

```bash
tectonic -X compile main.tex
```

## License

This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE).
