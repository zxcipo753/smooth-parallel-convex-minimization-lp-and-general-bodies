# Smooth Parallel Convex Minimization on ℓₚ Balls and Every Known Convex Body

**Authors:** Qian Peng (corresponding author, `qianpeng@student.unimelb.edu.au`) and Peiwei Wu

## Overview

This repository contains the manuscript (`main.tex`, `main.pdf`) and standalone verification suite (`verify.py`) for *Smooth Parallel Convex Minimization on $\ell_p$ Balls and Every Known Convex Body*.

### Main Results

Let $K \subset \mathbb{R}^d$ be a known compact convex body of affine dimension $d$, and consider minimizing a convex function $f$ with $L$-Lipschitz gradient in the parallel exact-gradient oracle model at dimensionless accuracy $\eta = \varepsilon/L$.

1. **Exact Dimension-Accuracy Exponents on $\ell_p$ Balls and the Simplex (Theorem 1):** At $\eta = d^{-\alpha}$ ($\alpha > 0$) with sufficiently large polynomial batch width $Q = \operatorname{poly}(d, 1/\eta)$ (upper bounds, in the parallel query-depth model with unbounded local computation) and any fixed polynomial width $Q = \operatorname{poly}(d)$ (lower bounds, allowing arbitrary global joint value-and-gradient queries):
   - **$B_p^d$ ($1 \le p \le 2$):** $\widetilde{\Theta}\bigl(\min\{\eta^{-1/2},\, (d^{2-2/p}/\eta)^{1/3},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha/2,\, (\alpha + 2 - 2/p)/3,\, 1/2\}$.
   - **$B_p^d$ ($2 \le p < \infty$):** $\widetilde{\Theta}\bigl(\min\{\eta^{-p/(p+2)},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha p/(p+2),\, 1/2\}$ (matching sequential acceleration up to constants for fixed finite $p \ge 2$ and $\alpha < (1 + 2/p)/2$, and sharpening to $\Omega(\sqrt{d \log d})$ on $B_2^d$ for $\alpha > 1$, refuting any $\widetilde{O}(d^{1/3})$ Euclidean ceiling).
   - **$B_\infty^d$ ($p = \infty$):** $\widetilde{\Theta}\bigl(\min\{\eta^{-1},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha,\, 1/2\}$.
   - **Probability simplex $\Delta_{d+1}$ and $B_1^d$:** $\widetilde{\Theta}\bigl(\min\{\eta^{-1/3},\, \sqrt{d}\}\bigr)$, exponent $\min\{\alpha/3,\, 1/2\}$ — strictly surpassing Nesterov's sequential $T^{-2}$ rate to achieve $\widetilde{O}(T^{-3})$ error in $T$ parallel rounds.
2. **Universal Envelopes over All Known Convex Bodies (Theorem 2):** Measuring displacements in the affine-invariant difference norm $D = K - K$, every compact convex body requires $\widetilde{\Omega}(\min\{\eta^{-1/3}, \sqrt{d}\})$ rounds and admits $\widetilde{O}(\min\{\eta^{-1}, \sqrt{d}\})$ rounds. Both envelopes are attained in powers (on simplices and hypercubes), collapsing uniformly to exponent $1/2$ on every body for all $\alpha \ge 3/2$.
3. **Arbitrarily High Precision at Fixed Polynomial Width (Theorems 3 & 4):** Refuting the linear-in-$d$ conjecture $\Omega(\frac{d}{\ln Q}\ln(1/\eta))$ of Nemirovski (1994) and Diakonikolas–Guzmán (2020) on every convex body, we prove an unconditional lower bound $\Omega(\sqrt{d/U}\,\log(1/\eta))$ for all $\eta \le \exp(-80 U)$ (where $U = \log(10^5(Q+1)d^3)$) with no upper restriction on $\log(1/\eta)$, and a matching fixed-width upper bound $O(\sqrt{d}\log^{5/2}(2d)[1 + \log_+(1/\eta)/\log(2d)])$ with a single polynomial batch width $Q_0(d)$ independent of $\eta$.

## Verification

The standalone verification script `verify.py` uses only the Python 3 standard library (`math`, `random`) and runs deterministically in isolated mode:

```bash
python3 -I -B -W error verify.py
```

It executes 8 verification suites (43,653 independent checks) validating core analytical inequalities across Sections 1–10: KKT exact exclusion and disjoint-block curvature, dense orthogonal barriers and simplex pullbacks, posterior-prediction Poisson-perspective identities and exact 3D Poisson derivatives, feasible symmetric-Poisson guards on $1 < p \le 2$, Gaussian-frame trace-exponential and restoration-law identities, nested-level superpolynomial-precision margins, one-sided perspective quadrature against steep cliff walls, affine minorant certification, and phase-diagram branch consistency.

## Building the Manuscript

Compile `main.tex` with Tectonic (0 warnings):

```bash
tectonic -X compile main.tex
```

## License

This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE).
