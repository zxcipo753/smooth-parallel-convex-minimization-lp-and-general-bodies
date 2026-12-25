"""
Standalone verification suite for
  "Parallel Query Depth for Smooth Convex Minimization on l_p Balls and General Convex Bodies"

Requires Python 3.8+ and only its standard library (cmath, decimal, fractions,
itertools, math, random). Run in isolated mode with assertions enabled
    python3 -I -B -W error verify.py

The deterministic numerical and exact rational checks cover selected
identities, inequalities, edge cases and finite-dimensional examples in
Sections 1-17. A counted case may contain several assertions. The proofs of
concentration, minimax transfer, geometric existence and asymptotic rates
are analytic. The tests do not implement the full algorithms.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as Frac
from itertools import product
import cmath
import math
import random

if not __debug__:
    raise RuntimeError("Assertions must be enabled for verification.")


# ============================================================================
# Minimal numerical linear-algebra & scalar-optimization helpers (pure stdlib)
# ============================================================================
def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm2(a):
    return math.sqrt(sum(x * x for x in a))


def _norm_p(a, p):
    if math.isinf(p):
        return max((abs(x) for x in a), default=0.0)
    return sum(abs(x) ** p for x in a) ** (1.0 / p)


def _avg_norm_p(a, p):
    if math.isinf(p):
        return max((abs(x) for x in a), default=0.0)
    return (sum(abs(x) ** p for x in a) / len(a)) ** (1.0 / p)


def _matvec(A, x):
    return [_dot(row, x) for row in A]


def _matmul(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
    BT = [[B[r][c] for r in range(k)] for c in range(m)]
    return [[_dot(A[i], BT[j]) for j in range(m)] for i in range(n)]


def _transpose(A):
    return [list(col) for col in zip(*A)]


def _trace(A):
    return sum(A[i][i] for i in range(len(A)))


def _outer(x, y):
    return [[xi * yj for yj in y] for xi in x]


def _mat_add(A, B, scale_b=1.0):
    n = len(A)
    return [[A[i][j] + scale_b * B[i][j] for j in range(n)] for i in range(n)]


def _mat_scale(A, c):
    return [[c * x for x in row] for row in A]


def _gram_schmidt(cols):
    """Orthonormalize a list of column vectors in R^d."""
    basis = []
    for v in cols:
        w = list(v)
        for q in basis:
            proj = _dot(w, q)
            w = [wi - proj * qi for wi, qi in zip(w, q)]
        nw = _norm2(w)
        if nw > 1e-12:
            basis.append([wi / nw for wi in w])
    return basis


def _jacobi_eigh(A, tol=1e-13, max_sweeps=60):
    """Approximate a real symmetric eigendecomposition by Jacobi rotations.

    Skip off-diagonal entries of magnitude at most tol and stop after at
    most max_sweeps sweeps. The returned eigenvalues are floating-point
    estimates without certified error bounds.
    """
    n = len(A)
    M = [[0.5 * (A[i][j] + A[j][i]) for j in range(n)] for i in range(n)]
    Q = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = abs(M[p][q])
                if apq > max_off:
                    max_off = apq
                if apq <= tol:
                    continue
                app, aqq, val = M[p][p], M[q][q], M[p][q]
                tau = (aqq - app) / (2.0 * val)
                t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    if k != p and k != q:
                        mkp, mkq = M[k][p], M[k][q]
                        M[k][p] = M[p][k] = c * mkp - s * mkq
                        M[k][q] = M[q][k] = s * mkp + c * mkq
                M[p][p] = c * c * app - 2.0 * s * c * val + s * s * aqq
                M[q][q] = s * s * app + 2.0 * s * c * val + c * c * aqq
                M[p][q] = M[q][p] = 0.0
                for k in range(n):
                    qkp, qkq = Q[k][p], Q[k][q]
                    Q[k][p] = c * qkp - s * qkq
                    Q[k][q] = s * qkp + c * qkq
        if max_off <= tol:
            break
    vals = [M[i][i] for i in range(n)]
    return vals, Q


def _sym_func(A, fn):
    vals, Q = _jacobi_eigh(A)
    fvals = [fn(v) for v in vals]
    n = len(A)
    return [[sum(Q[i][k] * fvals[k] * Q[j][k] for k in range(n)) for j in range(n)] for i in range(n)]


def _sym_inv(A):
    return _sym_func(A, lambda v: 1.0 / v)


def _sym_exp(A):
    return _sym_func(A, math.exp)


def _sym_logdet(A):
    vals, _ = _jacobi_eigh(A)
    return sum(math.log(v) for v in vals)


def _sym_mineig(A):
    vals, _ = _jacobi_eigh(A)
    return min(vals)


def _golden_min(f, lo, hi, iters=85):
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    xm = 0.5 * (a + b)
    return xm, f(xm)


def _dirichlet(rng, m, alpha=0.1):
    xs = [rng.gammavariate(alpha, 1.0) for _ in range(m)]
    s = sum(xs)
    if s <= 0.0:
        return [1.0 / m] * m
    return [x / s for x in xs]


# ============================================================================
# SUITE 1: Sections 2.2 & 3.1 -- Regularized maximum M_{lambda,q},
#          disjoint-blocks curvature, convexity, exact exclusion, comparison u
# ============================================================================
def _clip_c(z):
    a = abs(z)
    out = a if a <= 1.0 else (1.5 - 0.5 * (2.0 - a) ** 2 if a <= 2.0 else 1.5)
    return math.copysign(out, z) if z != 0.0 else 0.0


def _clip_c_prime(z):
    a = abs(z)
    return 1.0 if a <= 1.0 else (2.0 - a if a <= 2.0 else 0.0)


def _corr_k(z):
    return abs(z) - abs(_clip_c(z))


def _corr_k_prime(z):
    a = abs(z)
    if a <= 1.0:
        return 0.0
    mag = (a - 1.0) if a <= 2.0 else 1.0
    return math.copysign(mag, z)


def _solve_M_lq(s, lam, q):
    """Numerical KKT solver (80-step bisection) for M_{lam,q}(s) = max_{w in Delta_<=} (w.s - (lam/2)||w||_q^2)."""
    r = q / (q - 1.0)

    def w_of_mu(mu):
        u = [max(0.0, si - mu) for si in s]
        nr = _norm_p(u, r)
        if nr == 0.0:
            return [0.0] * len(s)
        denom = lam * (nr ** (r - 2.0))
        return [(ui ** (r - 1.0)) / denom for ui in u]

    mmax = max(s)
    if mmax <= 0.0:
        return 0.0, [0.0] * len(s)
    w0 = w_of_mu(0.0)
    if sum(w0) <= 1.0:
        val = _dot(w0, s) - 0.5 * lam * (_norm_p(w0, q) ** 2)
        return val, w0
    lo, hi = 0.0, mmax
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sum(w_of_mu(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    w = w_of_mu(0.5 * (lo + hi))
    val = _dot(w, s) - 0.5 * lam * (_norm_p(w, q) ** 2)
    return val, w


def test_suite_1_disjoint_blocks():
    rng = random.Random(20261223)
    checks = 0
    for q in [1.15, 1.5, 2.0]:
        r = q / (q - 1.0)
        lam = 0.05
        max_ratio = 0.0
        for _ in range(200):
            s1 = [rng.gauss(0.0, 1.0) for _ in range(12)]
            step = rng.uniform(1e-4, 0.5)
            s2 = [x + rng.gauss(0.0, step) for x in s1]
            v1, w1 = _solve_M_lq(s1, lam, q)
            v2, w2 = _solve_M_lq(s2, lam, q)
            assert v2 >= v1 + _dot(w1, [b - a for a, b in zip(s1, s2)]) - 1e-10
            mmax = max(s1)
            for j, sj in enumerate(s1):
                if mmax > sj + lam + 1e-9:
                    assert w1[j] == 0.0
            dq = _norm_p([b - a for a, b in zip(w1, w2)], q)
            dr = _norm_p([b - a for a, b in zip(s1, s2)], r)
            if dr > 1e-12:
                max_ratio = max(max_ratio, dq / dr)
            checks += 1
        assert max_ratio <= 1.0 / (lam * (q - 1.0)) + 1e-6

    N, m = 6, 8
    n = 2 * m * N
    perm = list(range(n))
    rng.shuffle(perm)
    blocks = [perm[i * m : (i + 1) * m] for i in range(N)]
    signs = [[rng.choice((-1.0, 1.0)) for _ in range(m)] for _ in range(N)]
    lam = 1.0 / (16.0 * N)
    for p in [2.0, 3.0, 5.0, 20.0, float("inf")]:
        r = min(p, max(2.0, math.log(N)))
        q = r / (r - 1.0)

        def eval_HB(y):
            cy = [_clip_c(yj) for yj in y]
            cyp = [_clip_c_prime(yj) for yj in y]
            H = sum(_corr_k(yj) for yj in y) / m
            gH = [_corr_k_prime(yj) / m for yj in y]
            s_vec = []
            for i in range(N):
                idx = blocks[i]
                si = 1.0 - (i + 1) / (4.0 * N) - sum(signs[i][k] * cy[idx[k]] for k in range(m)) / m
                s_vec.append(si)
            B, w = _solve_M_lq(s_vec, lam, q)
            grad = list(gH)
            for i in range(N):
                wi = w[i]
                if wi == 0.0:
                    continue
                idx = blocks[i]
                for k in range(m):
                    j = idx[k]
                    grad[j] += wi * (-signs[i][k] * cyp[j] / m)
            return H + B, grad

        max_curv = 0.0
        for trial in range(120):
            scale = rng.choice((0.1, 1.0, 2.5))
            y0 = [rng.gauss(0.0, scale) for _ in range(n)]
            h = [0.0] * n
            if trial % 4 == 0:
                h[blocks[trial % N][0]] = 1.0
            elif trial % 4 == 1:
                for k, j in enumerate(blocks[trial % N]):
                    h[j] = signs[trial % N][k]
            elif trial % 4 == 2:
                for i in range(N):
                    for k, j in enumerate(blocks[i]):
                        h[j] = signs[i][k]
            else:
                h = [rng.gauss(0.0, 1.0) for _ in range(n)]
            hp = _avg_norm_p(h, p)
            h = [hi / hp for hi in h]
            eps = 1e-4
            v0, g0 = eval_HB(y0)
            v1, g1 = eval_HB([a + eps * b for a, b in zip(y0, h)])
            assert v1 >= v0 + eps * _dot(g0, h) - 1e-8
            curv = _dot([b - a for a, b in zip(g0, g1)], h) / eps
            assert curv >= -1e-6
            max_curv = max(max_curv, curv)
            checks += 1
        theo = 1024.0 * r * (N ** (1.0 + (0.0 if math.isinf(p) else 2.0 / p)))
        assert max_curv <= theo

    u = [0.0] * n
    for i in range(N):
        for k, j in enumerate(blocks[i]):
            u[j] = signs[i][k]
    for p in [2.0, 3.0, float("inf")]:
        assert _avg_norm_p(u, p) <= 1.0 + 1e-12
    assert sum(_corr_k(uj) for uj in u) == 0.0

    # Frank-Wolfe query-1 induction & Prop 2.2 power coefficient 2^{p-3} >= 1/2
    for j in range(1, 500):
        assert j * (j + 2) + (j + 1) < (j + 1) * (j + 2)
        checks += 1
    for p_int in [2, 3, 4, 5, 8, 16]:
        assert Frac(1, 2 ** (p_int - 1)) * Frac(4 ** (p_int - 2), 1) == Frac(2) ** (p_int - 3) >= Frac(1, 2)
        checks += 1
    print(f"[PASS] Suite 1 (Sections 2 & 3.1 disjoint blocks & elementary bounds): {checks} checks")
    return checks


# ============================================================================
# SUITE 2: Section 3.2 -- Dense orthogonal barrier (1 <= p <= 2) & simplex map
# ============================================================================
def test_suite_2_dense_barrier():
    rng = random.Random(20261224)
    checks = 0
    d, N = 64, 4
    t = 1e-4 / (2.0 * N)
    R = 1.0 / (512.0 * N * t)
    cols = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(N)]
    V = _gram_schmidt(cols)
    for i in range(N):
        for scale in [0.1, 1.0, 5.0, 50.0, 1e5]:
            old_coeffs = [rng.uniform(-500.0, 500.0) for _ in range(i)]
            y = [0.0] * d
            for k in range(i):
                for r in range(d):
                    y[r] += old_coeffs[k] * V[k][r]
            rem = [rng.gauss(0.0, 1.0) for _ in range(d)]
            for v in V:
                proj = _dot(rem, v)
                rem = [a - proj * b for a, b in zip(rem, v)]
            nrem = _norm2(rem)
            rem = [a / nrem for a in rem]
            rem_norm = scale * R
            fut_coeffs = [rng.uniform(-0.99, 0.99) * t * rem_norm for _ in range(N - i)]
            for r in range(d):
                y[r] += rem[r] * rem_norm
                for k in range(N - i):
                    y[r] += fut_coeffs[k] * V[i + k][r]
            Pi_y = list(y)
            for k in range(i):
                proj = _dot(Pi_y, V[k])
                Pi_y = [a - proj * b for a, b in zip(Pi_y, V[k])]
            norm_Piy = _norm2(Pi_y)
            fut_dots = [_dot(V[j], y) for j in range(i, N)]
            assert max(abs(x) for x in fut_dots) <= t * norm_Piy + 1e-8
            r0 = norm_Piy / R
            W_lb = max(0.0, r0 - 0.5)
            s_vec = [1.0 - (j + 1) / (4.0 * N) - _dot(V[j], y) for j in range(N)]
            if W_lb >= 4.0 and i + 1 < N:
                assert max(s_vec[i + 1 :]) < W_lb - 1.0
            if r0 < 4.5 and i + 1 < N:
                assert s_vec[i] - max(s_vec[i + 1 :]) > 1.0 / (16.0 * N)
            checks += 1

    for m in [4, 11, 50]:
        k = m // 2
        for _ in range(50):
            z = [rng.gauss(0.0, 1.0) for _ in range(k)]
            nz = sum(abs(zi) for zi in z)
            rad = rng.uniform(0.01, 1.0)
            z = [zi * rad / nz for zi in z]
            x = [0.0] * m
            for j in range(k):
                x[2 * j] = max(z[j], 0.0)
                x[2 * j + 1] = max(-z[j], 0.0)
            rem = 1.0 - sum(x)
            x[0] += rem / 2.0
            x[1] += rem / 2.0
            assert min(x) >= -1e-12 and abs(sum(x) - 1.0) < 1e-12
            z_back = [x[2 * j] - x[2 * j + 1] for j in range(k)]
            assert max(abs(a - b) for a, b in zip(z_back, z)) < 1e-12
            checks += 1
    # t/R = 512 N t^2 <= 1/(512 N) < 1/(64 N) whenever N t <= 1e-4
    for N_chk in [2, 5, 20, 100, 1000]:
        for nt in [1e-8, 1e-6, 1e-5, 1e-4]:
            t_chk = nt / N_chk
            R_chk = 1.0 / (512.0 * N_chk * t_chk)
            assert abs((t_chk / R_chk) - 512.0 * N_chk * (t_chk ** 2)) < 1e-15
            assert t_chk / R_chk <= 1.0 / (512.0 * N_chk) < 1.0 / (64.0 * N_chk)
            checks += 1
    print(f"[PASS] Suite 2 (Section 3.2 dense orthogonal barrier & simplex pullback): {checks} checks")
    return checks


# ============================================================================
# SUITE 3: Section 5 -- Simplex T^{-3} posterior & Poisson perspective checks
# ============================================================================
def test_suite_3_simplex_t3():
    rng = random.Random(20261225)
    checks = 0
    # Two jump sizes. Compare the exact chi-square exponent with entropy.
    for m, t in product((2, 5, 21), (1, 2, 64, 2048)):
        h = 1 / t
        for step in range(40):
            p = _dirichlet(rng, m, 0.24)
            q = _dirichlet(rng, m, 0.5)
            C = [t * v for v in _dirichlet(rng, m, 0.4)]
            C[0] = 0.
            cost = div = 0.
            for v, z, c in zip(p, q, C):
                M = max(v, 1 / m) * rng.uniform(.5, 2)
                M = max(M, 1 / m)
                beta = min(M, c)
                a = h * M / max(M, c)
                w = min(z, 2 * v)
                assert h / (32 * m * t) <= a <= h * (1 + 1e-14)
                assert a * (c - beta + v) >= h * v / 2 - 1e-18
                cost += (w - v)**2 / (a * (c - beta + v))
                div += z * math.log(z / v) + v - z
                if z > 2 * v:
                    assert z * math.log(z / v) <= 4*(z*math.log(z/v)+v-z)
                new_M = M + z
                new_a = h * new_M / max(new_M, c)
                assert c * (new_a - a) <= h * z + 1e-13
                assert beta*h + (c-beta)*a <= 2*h*M + 1e-13
            assert cost * h <= 12 * div + 1e-10
            checks += 1

    # Two active coordinates suffice for a growing log second moment.
    # With m = 2**t and T = t the update to the first vertex is accepted.
    for t in (8, 32, 64, 256):
        h = 1 / t
        B = math.log(2 * (2**t) * t)
        assert math.log(2) <= B*h
        log_moment = 0.
        for c, target in zip((0., float(t)), (1., 0.)):
            a = h * .5 / max(.5, c)
            log_moment += (target - .5)**2 / (a * (c - min(c, .5) + .5))
        assert log_moment == t and log_moment <= 12*B
        checks += 1

    # Enumerate the law of two independent split counts. The unchanged tail
    # (N > floor(4k)) contributes the unchanged Poisson probabilities.
    for k, frac, ratio in product((1., 1.05, 1.75, 3, 6.125), (.01, .4, .9),
                                  (2.0001, 3.5, 15, 80)):
        rho = (frac, 1-frac)
        means = [k*v/2 * min(1., 1/(ratio-2)) for v in rho]
        def pmf(mu, j):
            return math.exp(-mu)*mu**j/math.factorial(j)
        cap = math.floor(4*k)
        gamma = sum(pmf(sum(means), j) for j in range(cap+1))
        assert 1-gamma <= math.exp(-3*k) + 2e-15
        j0 = int(k/gamma)
        rem = k/gamma - j0
        probs = {}
        for a in range(cap+1):
            for b in range(cap+1-a):
                p0 = pmf(means[0],a)*pmf(means[1],b)
                for j, weight in ((j0, 1-rem), (j0+1, rem)):
                    assert j <= 3*k
                    for l in range(j+1):
                        key = a+l,b+j-l
                        mass = p0*weight*math.comb(j,l)*frac**l*(1-frac)**(j-l)
                        probs[key] = probs.get(key,0) + mass
        assert abs(sum(probs.values())-gamma) < 1e-12
        for i in (0,1):
            gain = sum(key[i]*p for key,p in probs.items())
            gain -= means[i]*(gamma-pmf(sum(means),cap))
            assert abs(gain-k*rho[i]) < 2e-12
        for (a,b), prob in probs.items():
            ref = pmf(means[0],a)*pmf(means[1],b)
            assert prob/ref <= (14*ratio)**(3*k)*(1+1e-12)
        checks += 1

    # Entropy telescope on the uniform leaves of a binary tree.
    for n in (2, 4, 8, 16, 32):
        cost = jumps = 0.
        for leaf in range(n):
            m = n
            old = 1/n
            while m > 1:
                m //= 2
                z = 1/m
                cost += m*(z*math.log(z/old)+old-z+old)/n
                jumps += (z-old)/n
                old = z
        assert abs(cost-math.log(n)) < 1e-12 and jumps <= cost
        checks += 1

    # Truncated 3D Poisson summation & finite-difference check of dPhi_a(C)/da_i on a non-quadratic smooth convex F
    o = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]

    def raw_f(u):
        return 0.25 * (u[0] - 1.0 / 3.0) ** 2 + 0.05 * math.log(1.0 + math.exp(2.0 * (u[1] - u[2])))

    def raw_g(u):
        sig = 1.0 / (1.0 + math.exp(-2.0 * (u[1] - u[2])))
        return [0.5 * (u[0] - 1.0 / 3.0), 0.1 * sig, -0.1 * sig]

    raw_fo = raw_f(o)
    raw_go = raw_g(o)

    def F_func(z):
        return raw_f(z) - raw_fo - _dot(raw_go, [zi - oi for zi, oi in zip(z, o)])

    def g_F(z):
        gz = raw_g(z)
        return [a - b for a, b in zip(gz, raw_go)]

    def H_persp(Y):
        s = sum(Y)
        return 0.0 if s == 0.0 else s * F_func([yi / s for yi in Y])

    def g0_persp(Y):
        s = sum(Y)
        if s == 0.0:
            return 0.0
        z = [yi / s for yi in Y]
        fz, gz = F_func(z), g_F(z)
        return fz + gz[0] - _dot(gz, z)

    K = 32

    def phi_and_deriv(C, a):
        lam = [C[i] / a[i] for i in range(3)]
        ps = [[math.exp(-l_i) * (l_i**k) / math.factorial(k) for k in range(K)] for l_i in lam]
        for p_i in ps:
            assert abs(sum(p_i) - 1.0) < 1e-8
        phi, bracket_exp = 0.0, 0.0
        for k0 in range(K):
            p0 = ps[0][k0]
            if p0 < 1e-14:
                continue
            for k1 in range(K):
                p01 = p0 * ps[1][k1]
                if p01 < 1e-14:
                    continue
                for k2 in range(K):
                    prob = p01 * ps[2][k2]
                    if prob < 1e-14:
                        continue
                    Y = [k0 * a[0], k1 * a[1], k2 * a[2]]
                    hY = H_persp(Y)
                    phi += prob * hY
                    Yp = [Y[0] + a[0], Y[1], Y[2]]
                    hYp = H_persp(Yp)
                    bracket_exp += prob * (g0_persp(Yp) - (hYp - hY) / a[0])
        return phi, (C[0] / a[0]) * bracket_exp

    C_test = [2.5, 3.0, 1.5]
    a_test = [0.6, 0.5, 0.7]
    _, d_exact = phi_and_deriv(C_test, a_test)
    eps = 1e-5
    phi_p, _ = phi_and_deriv(C_test, [a_test[0] + eps, a_test[1], a_test[2]])
    phi_m, _ = phi_and_deriv(C_test, [a_test[0] - eps, a_test[1], a_test[2]])
    d_fd = (phi_p - phi_m) / (2.0 * eps)
    assert abs(d_exact - d_fd) < 1e-6 and d_exact >= -1e-12
    checks += 1

    # witness: at T=2, uniform binary posterior C=(4,4), a=(1,1), F(z)=(z_1-z_2)^2/2,
    # Phi_a(C) strictly exceeds H_l(C) by (1 - exp(-8))/2 > 0 while both dominate 0.
    C_bin = [4.0, 4.0]
    a_bin = [1.0, 1.0]
    K_bin = 40
    p_bin = [math.exp(-4.0) * (4.0 ** k) / math.factorial(k) for k in range(K_bin)]
    phi_bin = 0.0
    for k0 in range(K_bin):
        for k1 in range(K_bin):
            if k0 + k1 > 0:
                s_tot = float(k0 + k1)
                phi_bin += p_bin[k0] * p_bin[k1] * 0.5 * ((k0 - k1) ** 2) / s_tot
    # Exact identity: E[(X-Y)^2/(2(X+Y)) 1_{X+Y>0}] = (1 - exp(-8))/2 for X,Y ~ Pois(4)
    assert abs(phi_bin - 0.5 * (1.0 - math.exp(-8.0))) < 1e-10
    assert phi_bin > 0.49  # H_l(C) = 0, so Phi_a(C) strictly dominates H_l(C)
    checks += 1
    print(f"[PASS] Suite 3 (Section 5 simplex, two jumps, insertion law and perspective): {checks} checks")
    return checks


# ============================================================================
# SUITE 4: Section 6 -- Feasible sampling on 1 < p <= 2
# ============================================================================
def test_suite_4_feasible_small_p():
    checks = 0
    for p in [1.05, 1.2, 4.0 / 3.0, 1.5, 1.9, 2.0]:
        kappa = p - 1.0
        for d in [4, 16, 64, 512]:
            D = d ** (1.0 - 1.0 / p)
            C0 = 100.0
            T = max(int(math.ceil(D**2)), 1000)
            for _ in range(5):
                ell = math.log(2.0 * d * T)
                B = C0 * (ell**3)
                T_req = (2**32) * (B**2) * (ell**2) / (kappa**2)
                if T >= T_req:
                    break
                T = int(math.ceil(T_req * 1.5))
            h = 1.0 / T
            ell = math.log(2.0 * d * T)
            B = C0 * (ell**3)
            a = 512.0 * B * D * (h**2.5) / kappa
            for s in [1.0001 / T, 10.0 / T, 0.01, 0.5]:
                S = 4.0 * D * math.sqrt(s / kappa)
                sum_V = B * (S**2) * (h**3)
                delta_1 = math.sqrt(3.0 * B) * S * math.sqrt(h)
                r_1 = 3.0 * S * h
                exp_abs_jumps = sum_V / a + h * delta_1
                assert exp_abs_jumps <= s / 16.0
                assert s / a >= kappa * T / (512.0 * B) - 1e-6
                assert s / a >= 1e4 * ell
                assert h * r_1 <= s / 4.0
                assert s / (8.0 * a) >= 100.0 * ell
                assert sum_V / (a**2) + h * delta_1 / a <= T**2
                checks += 1

    # Lemma 6.1. The affine expectation is independent of the variances.
    # Check its cancellation exactly, separately from the truncated sum.
    x0 = (Frac(1, 10), Frac(-3, 20))
    jump = Frac(3, 100)
    V1 = (Frac(2, 1000), Frac(3, 1000))
    V2 = (Frac(3, 1000), Frac(45, 10000))
    slopes = (100000, -200000)
    for V in (V1, V2):
        rates = [v / (2 * jump**2) for v in V]
        signed_means = [x + jump*rate - jump*rate for x, rate in zip(x0, rates)]
        assert _dot(slopes, signed_means) == _dot(slopes, x0) == 40000
        for i in range(2):
            # At an off-center count realization test the affine part of
            # the symmetric second difference in the Poisson derivative.
            z = [x0[0] + 7*jump, x0[1] - 11*jump]
            plus, minus = z[:], z[:]
            plus[i] += jump
            minus[i] -= jump
            assert _dot(slopes, plus) + _dot(slopes, minus) == 2*_dot(slopes, z)
        checks += 1

    # K is the first omitted count in each of the four Poisson variables.
    # If any count is omitted their sum N >= K, with N ~ Pois(L), L <= 9.
    # ||x0+W|| <= .2+.03*N and log(1+exp(u)) <= log(2)+|u|, so the
    # nonnegative residual below is bounded by (1+N)^2. Use the Poisson
    # shifts for N(N-1)+3N+1 and P(N>=j) <= E[binom(N,j)] = L^j/j!.
    K = 56
    def truncated_residual(V):
        L = sum(V) / jump**2
        assert L <= 9
        def tail(j):
            return L**j / math.factorial(j)
        omitted = L**2 * tail(K-2) + 3*L * tail(K-1) + tail(K)

        def difference_pmf(rate):
            p = [math.exp(-rate)]
            for j in range(1, K):
                p.append(p[-1] * rate / j)
            return [(j, math.fsum(p[i]*p[i+abs(j)] for i in range(K-abs(j))))
                    for j in range(1-K, K)]

        d0, d1 = (difference_pmf(float(v / (2*jump**2))) for v in V)
        def residual(i, j):
            x, y = float(x0[0] + jump*i), float(x0[1] + jump*j)
            return .3*math.log1p(math.exp(.8*x - .6*y)) + .1*(x*x + y*y)
        estimate = math.fsum(p*q*residual(i, j) for i, p in d0 for j, q in d1)
        return estimate, omitted

    f1, tail1 = truncated_residual(V1)
    f2, tail2 = truncated_residual(V2)
    assert tail1 + tail2 < Frac(3, 10**18)
    # Enclose the full difference using the one-sided truncation bounds.
    # The separate numerical allowance is for floating-point arithmetic.
    delta_v = float(sum(V2) - sum(V1))
    lower = f2 - f1 - float(tail1) - 1e-14
    upper = f2 - f1 + float(tail2) + 1e-14
    assert 0 <= lower <= upper <= 2*delta_v
    # The Hessian of this particular residual lies between .2 I and .275 I.
    assert .1*delta_v <= lower <= upper <= .1375*delta_v
    checks += 1

    # Perturbed accelerated recurrence of Prop. 2.2 (boundary centers, alternating gradient errors, huge affine slopes)
    for T_chk, c_chk, l_chk, curv_chk, d_sgn in product(
        [1, 2, 5, 11, 39],
        [-1.0, 0.0, 1.0],
        [-1e6, -1.0, -0.1, 0.0, 0.1, 1.0, 1e6],
        [0.0, 0.125, 1.0],
        [-1.0, 1.0],
    ):
        if curv_chk > 0.0:
            opt = max(-1.0, min(1.0, -l_chk / curv_chk))
        else:
            opt = -1.0 if l_chk > 0.0 else (1.0 if l_chk < 0.0 else 0.0)
        xi_chk = T_chk ** (-4)
        v_it = x_it = c_chk
        agg = 0.0
        for j_it in range(1, T_chk + 1):
            a_it = (2 * j_it - 1) / 4.0
            A_it = (j_it * j_it) / 4.0
            y_it = x_it + (a_it / A_it) * (v_it - x_it)
            g_it = curv_chk * y_it + l_chk + d_sgn * ((-1.0) ** j_it) * xi_chk
            agg += a_it * g_it
            v_it = max(-1.0, min(1.0, c_chk - agg))
            x_it += (a_it / A_it) * (v_it - x_it)
        loss = (x_it - opt) * (l_chk + 0.5 * curv_chk * (x_it + opt))
        assert loss <= 2.0 * ((opt - c_chk) ** 2) / (T_chk ** 2) + 4.0 * xi_chk + 1e-10
        checks += 1
    print(f"[PASS] Suite 4 (Section 6 feasible small-p guards, symmetric Poisson & perturbed Prop. 2.2): {checks} checks")
    return checks


# ============================================================================
# SUITE 5: Section 8 -- Gaussian frame prices, frozen cuts, trace-exp,
#          doubling entropy, signed Lagrange weights, random-time law
# ============================================================================
def test_suite_5_gaussian_frames():
    rng = random.Random(19941)
    checks = 0

    def rand_psd(n, lo=0.125):
        cols = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        Q = _transpose(_gram_schmidt(cols))
        eigs = [lo * (10.0 ** rng.uniform(0.0, 3.0)) for _ in range(n)]
        return [[sum(Q[i][k] * eigs[k] * Q[j][k] for k in range(n)) for j in range(n)] for i in range(n)]

    zeta = 2.0 ** (-10)
    xi = zeta / 32.0
    chi = xi / 16.0
    for _ in range(300):
        n = rng.randrange(1, 6)
        G, D, Gp = rand_psd(n), rand_psd(n, 1.0), rand_psd(n)
        R = _sym_inv(D)
        sc = 10.0 ** rng.uniform(-3.0, 2.0)
        x = [rng.gauss(0.0, sc) for _ in range(n)]
        y = [rng.gauss(0.0, sc) for _ in range(n)]
        Ginv = _sym_inv(G)
        K = _sym_inv(_mat_add(D, Ginv))
        Ky = _matvec(K, y)
        Kx = _matvec(K, x)
        c = 1.0 + math.sqrt(1.0 + _dot(y, Ky))
        v = [ki / c for ki in Ky]
        Dp = _mat_add(_mat_add(D, _outer(x, x), 2.0), _outer(y, y), 2.0)
        Rp = _sym_inv(Dp)
        bx = math.sqrt(1.0 + _dot(x, Kx))
        h0 = bx - 1.0 - math.log((1.0 + bx) / 2.0)
        gain = _dot(v, y) - _dot(Kx, [yi - xi_ for xi_, yi in zip(x, y)]) / (1.0 + bx)
        assert gain + 1e-6 >= h0 + math.log(c / 2.0) >= (_sym_logdet(Dp) - _sym_logdet(D)) / 72.0 - 1e-6
        V = _sym_inv(_mat_add(G, R))
        Vp = _sym_inv(_mat_add(Gp, Rp))
        z = [zi / c for zi in _matvec(V, _matvec(R, y))]
        W = _outer(z, z)
        Ginv_v = _matvec(Ginv, v)
        assert _norm2([a - b for a, b in zip(z, Ginv_v)]) < 1e-6
        LD = _matmul(_matmul(V, _mat_add(R, Rp, -1.0)), V)
        assert _sym_mineig(_mat_add(_mat_scale(LD, 9.0), W, -1.0)) > -1e-7
        E = _mat_add(Vp, V, -1.0)
        X = _mat_add(_mat_scale(W, xi), E, -zeta)
        X2 = _matmul(X, X)
        diffG = _mat_add(Gp, G, -1.0)
        VdiffGV = _matmul(_matmul(V, diffG), V)
        assert _sym_mineig(_mat_add(_mat_scale(VdiffGV, zeta), _mat_add(X, X2, 2.0), -1.0)) > -1e-7
        A = _mat_add(rand_psd(n, 0.0005), V, -zeta)
        # Keep spectral norm moderate so exp(A) stays within IEEE-754 double range
        valsA, QA = _jacobi_eigh(A)
        cap = [max(-3.0, min(3.0, va)) for va in valsA]
        A = [[sum(QA[i][k] * cap[k] * QA[j][k] for k in range(n)) for j in range(n)] for i in range(n)]
        P = _sym_exp(A)
        Q_mat = _mat_scale(_matmul(_matmul(V, P), V), zeta)
        assert _trace(_sym_exp(_mat_add(A, X, 2.0))) <= _trace(P) + 2.0 * _trace(_matmul(Q_mat, diffG)) + 1e-6
        s_val = rng.uniform(0.0, 20.0)
        Y_mat = _mat_scale(W, chi * (s_val - 16.0))
        assert _trace(_sym_exp(_mat_add(_mat_add(A, X), Y_mat))) <= 0.5 * (
            _trace(P) + _trace(_sym_exp(_mat_add(A, Y_mat, 2.0)))
        ) + _trace(_matmul(Q_mat, diffG)) + 1e-6
        t_val = 10.0 ** rng.uniform(-6.0, 5.0)
        xv = rng.uniform(-40.0, 40.0)
        rv = rng.uniform(-20.0, 20.0)
        f_cut = lambda rr, tt: max(0.0, max(0.0, rr) ** 2 - tt)
        assert f_cut(rv - xv, t_val + xv * xv) + 1e-6 >= f_cut(rv, t_val) + (-2.0 * rv * xv if f_cut(rv, t_val) > 0 else 0.0)
        if rv > 0.0:
            bv = (rv * rv - t_val) / (2.0 * rv)
            assert (xv < bv) == (f_cut(rv - xv, t_val + xv * xv) > 0.0) == (f_cut(rv - xv, (rv - bv) ** 2) > 0.0)
        checks += 1

    # Doubling entropy & Gaussian likelihood second-moment bound
    for _ in range(1500):
        n = rng.randrange(1, 16)
        p = [10.0 ** rng.uniform(-3.0, 3.0) for _ in range(n)]
        t_val = sum(pi - 1.0 - math.log(pi) for pi in p)
        sumlog = sum(math.log(pi) for pi in p)
        assert sumlog <= math.sqrt(2.0 * n * t_val) + 1e-10
        assert 2.0 * t_val + sumlog >= n * (math.log(2.0) - 1.0) - 1e-10
        u = [rng.gauss(0.0, 1.0) for _ in range(n)]
        nu = _norm2(u)
        if nu > math.sqrt(20.0):
            u = [ui * math.sqrt(20.0) / nu for ui in u]
        q = [1.0 + rng.uniform(-1.0 / 64.0, 1.0 / 64.0) for _ in range(n)]
        log2 = sum(-math.log(qi) - 0.5 * math.log(2.0 - qi * qi) + (ui * ui) / (2.0 - qi * qi) for qi, ui in zip(q, u))
        assert log2 <= 2.0 * _dot(u, u) + 3.0 * sum((qi - 1.0) ** 2 for qi in q) + 1e-7
        checks += 1

    # Signed Lagrange interpolation weights
    for N in range(1, 18):
        b_w = [
            ((-1) ** (i - 1)) * 2.0 * (math.factorial(N) ** 2) / (math.factorial(N - i) * math.factorial(N + i))
            for i in range(1, N + 1)
        ]
        assert sum(abs(x) / (4.0 * i * i) for i, x in enumerate(b_w, 1)) <= 1.0 + 1e-12
        for j in range(N):
            assert abs(sum(x * ((i * i / (N**2)) ** j) for i, x in enumerate(b_w, 1)) - (1.0 if j == 0 else 0.0)) < 1e-10
        checks += 1

    # Random-time Laplace transform & restoration mixture ratio identity
    step = 0.001
    n_u = int(6.0 / step)
    for theta in [0.0, 0.001, 0.03, 0.0625]:
        a_val = math.sqrt(0.25 - 2.0 * theta)
        tot = 0.0
        for k in range(n_u):
            u = (k + 0.5) * step
            tot += 8.0 * u * u / math.sqrt(2.0 * math.pi) * math.exp(-0.5 * (2.0 * u - 0.5 / u) ** 2 + theta / (u * u))
        assert abs(step * tot - (0.5 + a_val) * math.exp(1.0 - 2.0 * a_val)) < 1e-8
        checks += 1

    step2 = 0.005
    n_uu = int(120.0 / step2)
    for T_val in [5.0, 30.0, 100.0]:
        c_val = 2.0 - T_val / 2.0
        pref = 8.0 / (math.sqrt(2.0 * math.pi * T_val) * T_val)
        for z_val in (c_val - 2.0, c_val - 1.0, c_val, c_val + 1.0, 0.0, 12.0):
            tot = 0.0
            for k in range(n_uu):
                u = (k + 0.5) * step2
                arg = (2.0 * u + (c_val - z_val) / u) ** 2 / (2.0 * T_val)
                if arg < 60.0:
                    tot += (1.0 + u * u) * math.exp(-arg)
            exact = 1.0 + z_val / T_val if z_val >= c_val else (4.0 - z_val) * math.exp(-4.0 * (c_val - z_val) / T_val) / T_val
            assert abs(step2 * pref * tot - exact) < 1e-5
            checks += 1

    # Gaussian curvature estimator at the first doubling
    # (A = 2 n^{-3}, R = n^2 I, Pi = 0) and unbiased quadratic-plus-projector triple.
    for dim_p03 in [2, 4, 8]:
        for n_p03 in [1e3, 1e5]:
            A_0 = 2.0 * (n_p03 ** (-3))
            R_scale = n_p03 ** 2
            N_lag = 16
            b_lag = [
                2.0 * (math.factorial(N_lag) ** 2) / (math.factorial(N_lag - i) * math.factorial(N_lag + i))
                for i in range(1, N_lag + 1)
            ]
            sum_b = sum(b_lag)
            assert sum_b >= 2.0 * N_lag / (N_lag + 1.0) - 1e-12
            # Without the quadratic term (I/n), the mollified local Hessian has norm <= 2/n,
            # so G_omitted has norm <= (2/n) * sum_b << 1/4 (would abort!).
            moll_norm_bound = 2.0 / n_p03
            assert moll_norm_bound * sum_b < 0.05 < 0.25
            # With the known quadratic term I/n transformed by A R^T (I/n) R = 2I,
            # M_0 >= (2 - 2/n) I and G = sum_b * M_0 >= (2 - 2/n) * sum_b * I >> 1/4 I.
            quad_local_hess = A_0 * (R_scale ** 2) / n_p03
            assert abs(quad_local_hess - 2.0) < 1e-12
            lam_min_M0 = quad_local_hess - moll_norm_bound
            lam_min_G = sum_b * lam_min_M0
            assert lam_min_M0 >= 1.0 - n_p03 ** (-5)
            assert dim_p03 * quad_local_hess + 2.0 * math.sqrt(dim_p03) / n_p03 <= 2.2 * dim_p03
            assert lam_min_G > 1.9 * sum_b > 0.25
            checks += 1

    # Integrate eq:unbiased-h on the non-axis ridge e(y) = |a.y|.
    # Use y = x + Rv with a nonzero local displacement v. Compare all
    # three derivatives (orders 0, 1, 2) of F_+ with the closed forms.
    a_r = [0.6, 0.8]
    R_r = [[2.0, -0.75], [0.25, 1.5]]
    Rt_r = _transpose(R_r)
    Pi_r = [[0.5, -0.5], [-0.5, 0.5]]
    A_r = 1.375
    aa_outer = _outer(a_r, a_r)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    gl_r = 2.0 * math.sqrt(6.0 / 5.0)
    gl_x1 = math.sqrt((3.0 - gl_r) / 7.0)
    gl_x2 = math.sqrt((3.0 + gl_r) / 7.0)
    gl_w1 = (18.0 + math.sqrt(30.0)) / 36.0
    gl_w2 = (18.0 - math.sqrt(30.0)) / 36.0
    gl_pts = ((-gl_x2, gl_w2), (-gl_x1, gl_w1), (gl_x1, gl_w1), (gl_x2, gl_w2))
    for n_q in (2.0, 8.0, 32.0):
        for t_q in (-3.0, -0.75, 0.0, 0.4, 2.0):
            v_local = [.5 + t_q/16, -.25]
            offset = _matvec(R_r, v_local)
            x_frame = [t_q*a_r[0]/n_q + .4 - offset[0],
                       t_q*a_r[1]/n_q - .3 - offset[1]]
            y_q = [x + d for x, d in zip(x_frame, offset)]
            assert abs(n_q*_dot(a_r, y_q) - t_q) < 1e-13
            # Exact projection a . y_q = t_q / n_q (since a . (0.4, -0.3) = 0)
            # Split z in [-14, 14] at kink z = -t_q into two smooth subintervals; 80 x 4-pt Gauss-Legendre panels each.
            val_q = 0.0
            grad_q = [0.0, 0.0]
            hess_q = [[0.0, 0.0], [0.0, 0.0]]
            for lo_z, hi_z in ((-14.0, -t_q), (-t_q, 14.0)):
                n_pan = 80
                dz = (hi_z - lo_z) / n_pan
                half_dz = 0.5 * dz
                for k_p in range(n_pan):
                    mid_z = lo_z + (k_p + 0.5) * dz
                    for gx, gw in gl_pts:
                        z_p = mid_z + half_dz * gx
                        wt = half_dz * gw * inv_sqrt2pi * math.exp(-0.5 * z_p * z_p)
                        fz = abs(t_q + z_p) / n_q
                        val_q += wt * (fz + _dot(y_q, y_q) / (2.0 * n_q))
                        for ii in range(2):
                            grad_q[ii] += wt * (n_q * fz * z_p * a_r[ii] + y_q[ii] / n_q)
                            for jj in range(2):
                                hess_q[ii][jj] += wt * (
                                    (n_q * n_q) * fz * (z_p * z_p - 1.0) * aa_outer[ii][jj]
                                    + (1.0 / n_q if ii == jj else 0.0)
                                )
            projected = _matvec(Pi_r, v_local)
            F_val_q = A_r * val_q + _dot(v_local, projected)/2
            frame_grad = _matvec(Rt_r, [A_r * g_i for g_i in grad_q])
            F_grad_q = [g + p for g, p in zip(frame_grad, projected)]
            F_hess_q = _mat_add(_mat_scale(_matmul(_matmul(Rt_r, hess_q), R_r), A_r), Pi_r)
            k_ref = sqrt_2_over_pi * math.exp(-0.5 * t_q * t_q)
            erf_ref = math.erf(t_q * inv_sqrt2)
            # Independently differentiate (v[0]-v[1])**2 / 4.
            contrast = v_local[0] - v_local[1]
            assert abs(contrast) > .5
            ref_val = A_r * ((k_ref + t_q * erf_ref) / n_q + _dot(y_q, y_q) / (2.0 * n_q))
            ref_val += contrast**2 / 4
            ref_grad = _matvec(Rt_r, [A_r * (a_r[ii] * erf_ref + y_q[ii] / n_q) for ii in range(2)])
            ref_grad[0] += contrast / 2
            ref_grad[1] -= contrast / 2
            ref_hess_phys = [
                [n_q * k_ref * aa_outer[ii][jj] + (1.0 / n_q if ii == jj else 0.0) for jj in range(2)]
                for ii in range(2)
            ]
            ref_hess = _mat_scale(_matmul(_matmul(Rt_r, ref_hess_phys), R_r), A_r)
            for ii, jj in product(range(2), repeat=2):
                ref_hess[ii][jj] += .5 if ii == jj else -.5
            assert abs(F_val_q - ref_val) < 1e-10
            assert _norm2([a - b for a, b in zip(F_grad_q, ref_grad)]) < 1e-10
            max_h_err = max(abs(F_hess_q[ii][jj] - ref_hess[ii][jj]) for ii in range(2) for jj in range(2))
            assert max_h_err < 1e-10
            checks += 1

    # Antithetic Monte Carlo gradient check of eq:unbiased-h on smooth convex e(y) = sqrt(1 + ||y||^2 / 4)
    n_mc = 10.0
    y_phys = [0.7, -0.4]
    def e_lip(v):
        return math.sqrt(1.0 + 0.25 * _dot(v, v))
    rng_mc = random.Random(80803)
    M_mc = 12000
    g_est = [0.0, 0.0]
    eps_fd = 1e-3
    h_fd_xp = [0.0, 0.0]
    h_fd_xm = [0.0, 0.0]
    for _ in range(M_mc):
        z = [rng_mc.gauss(0.0, 1.0), rng_mc.gauss(0.0, 1.0)]
        for sgn in (1.0, -1.0):
            zs = [sgn * z[0], sgn * z[1]]
            ev = e_lip([y_phys[0] + zs[0] / n_mc, y_phys[1] + zs[1] / n_mc])
            for i in range(2):
                g_est[i] += n_mc * ev * zs[i] + y_phys[i] / n_mc
                yp = list(y_phys); yp[i] += eps_fd
                ym = list(y_phys); ym[i] -= eps_fd
                h_fd_xp[i] += e_lip([yp[0] + zs[0] / n_mc, yp[1] + zs[1] / n_mc]) + _dot(yp, yp) / (2.0 * n_mc)
                h_fd_xm[i] += e_lip([ym[0] + zs[0] / n_mc, ym[1] + zs[1] / n_mc]) + _dot(ym, ym) / (2.0 * n_mc)
    denom_mc = 2.0 * M_mc
    g_est = [x / denom_mc for x in g_est]
    g_fd = [(h_fd_xp[i] - h_fd_xm[i]) / (denom_mc * 2.0 * eps_fd) for i in range(2)]
    assert _norm2([a - b for a, b in zip(g_est, g_fd)]) < 0.05
    # Flat-case analytical check: for e(y)=1, mollified Hessian = 0 and frame Hessian + Pi = (A/n) R^T R + Pi.
    A_f = 0.5
    R_f = [[2.0, 0.5], [0.0, 1.5]]
    Pi_f = [[1.0, 0.0], [0.0, 0.0]]
    RtR = _matmul(_transpose(R_f), R_f)
    Hf_flat = _mat_add(_mat_scale(RtR, A_f / n_mc), Pi_f)
    assert _sym_mineig(Hf_flat) > 0.1
    checks += 2

    # value-only forward-difference localization check on a 1-smooth convex quadratic on B_2^4
    d_vo = 4
    r0_vo = 1.0
    B_vo = 2.0
    # On B_2^d, ||u_i||_2 = 1 and sup_{||w||_2=1} ||w||_1 = sqrt(d)
    h_vo = min(r0_vo / 2.0, 2.0 * B_vo / (1.0 * math.sqrt(d_vo)))
    g_true = [1e6, -5e5, 3e5, -7e5]
    def f_vo(x):
        return _dot(g_true, x) + 0.5 * _dot(x, x)
    l_hat = [(f_vo([h_vo if j == i else 0.0 for j in range(d_vo)]) - f_vo([0.0] * d_vo)) / h_vo for i in range(d_vo)]
    dual_err = _norm2([a - b for a, b in zip(l_hat, g_true)])
    assert dual_err <= B_vo + 1e-12
    # Minimizer x* = -g_true / ||g_true|| (boundary of B_2^4) lies in widened slab <l_hat, x - z_hat> <= 3/2 B^2
    nl = _norm2(l_hat)
    z_hat = [-li / nl for li in l_hat]
    ng = _norm2(g_true)
    x_star = [-gi / ng for gi in g_true]
    assert _dot(l_hat, [a - b for a, b in zip(x_star, z_hat)]) <= 1.5 * (B_vo ** 2) + 1e-9
    checks += 2

    print(f"[PASS] Suite 5 (Section 8 Gaussian frames, trace-exp, restoration law, localization): {checks} checks")
    return checks


# ============================================================================
# SUITE 6: Section 9 (Theorem 3) -- Nested levels dominance & gap (eq:nested-gap)
# ============================================================================
def test_suite_6_nested_high_precision():
    rng = random.Random(57)
    checks = 0
    for _ in range(25000):
        G = 10.0 ** rng.uniform(-9.0, 0.0)
        theta = G / 128.0
        z = 10.0 ** rng.uniform(-12.0, 12.0)
        rhs = max(0.75 * G, z - 1.0)
        assert theta * (z + 1.0 / (2.0 * (1.0 - theta)) + theta) < rhs / 8.0
        assert theta / (2.0 * (1.0 - theta)) <= G / 8.0
        assert 1.0 / (2.0 * (1.0 - theta)) <= 1.0
        checks += 1

    # Section 9 separates V (accuracy per level) from U (width).
    # Represent very large widths by log(Q+1), without materializing Q.
    large_ratio = False
    for d_exp in [6, 8, 10, 12, 16, 30, 60]:
        d = 10**d_exp
        V = math.log(2e5) + 3*math.log(d)
        widths = [math.log(1 + d**degree) for degree in (0, 1, 2, 5, 10, 30)]
        widths.extend(k*math.log(2) for k in (math.isqrt(d), d//12000))
        for S in widths:
            U = math.log(1e5) + S + 3*math.log(d)
            if U > d/16384:
                continue
            large_ratio |= U > 1000*V
            t = 16.0 * math.sqrt(U / d)
            assert t <= 0.125
            N = math.floor(V/(64*t))
            assert 2 <= N <= d//2 and N*t <= V/64*(1+1e-14)
            assert math.log(2) + S + 2*math.log(N) - 4*U < math.log(.001)
            assert math.log(t / 4.0) >= -4.0 * math.log(d)
            k_rem = d - N + 1
            assert 0.5 * (k_rem - 1) * ((t / 4.0) ** 2) >= 4.0 * U
            lb = math.log1p(-t)
            ls = lb - math.log1p(3.0 * t)
            lA = -0.5 * math.log(4.0 * (-math.expm1(2.0 * N * lb)) / (2.0 * t - t * t))
            ltau = lA + N * lb
            lG = lb - math.log1p(t) + lA + (N - 1) * (ls + lb)
            lrad = math.log(t / 8.0) + ltau
            assert lG >= -V and lrad >= -V and lG < 0.0
            assert N >= V*math.sqrt(d/U)/2048.0
            for J in [2, 10, 1000, 100000]:
                lR = (J - 1) * (lG - math.log(128.0))
                gap = 2.0 * lR + lG
                lmu = min(lR + lrad - math.log(4.0), gap - math.log(16.0))
                logscale = -2.0 * math.log(8.0 * (d**2) * (d + 1.0))
                assert gap - math.log(2.0) + lmu + logscale >= -20.0 * V * J
                # R = floor(J*N/2) - 1 rounds + 1 output probe <= ceil(J/2)*N
                R_rounds = (J * N) // 2 - 1
                assert R_rounds + 1 <= ((J + 1) // 2) * N
                checks += 1
    assert large_ratio
    print(f"[PASS] Suite 6 (Section 9 nested-level obstruction & gap eq:nested-gap): {checks} checks")
    return checks


# ============================================================================
# SUITE 7: Section 10 (Theorem 4) -- Perspective quadrature, minorants,
#          anisotropic certification, and fixed-poly(d)-width parameter margins
# ============================================================================
def test_suite_7_fixed_width_certification():
    rng = random.Random(2026122310)
    checks = 0

    # Part A: One-sided Riemann quadrature U(y) under 10^7 cliff walls
    d = 4
    q = [0.2, -0.15, 0.1, -0.05]
    H_diag = [0.1, 0.2, 0.15, 0.05]
    cliff = 1e7

    def in_int_K(x):
        return (x[0] > -1.05) and (x[0] < 20.0) and (_norm2(x[1:]) < 5.0) and (_norm2(x) < 20.5)

    def phi(x):
        val = _dot(q, x) + sum(H_diag[i] * x[i] * x[i] for i in range(d))
        if x[0] > 1.2:
            val += cliff * ((x[0] - 1.2) ** 2)
        nr = _norm2(x)
        if nr > 1.5:
            val += cliff * ((nr - 1.5) ** 2)
        return val

    for _ in range(300):
        u = [rng.gauss(0.0, 1.0) for _ in range(d)]
        nu = _norm2(u)
        u = [ui / nu for ui in u]
        assert abs(phi(u)) <= 1.0

    def exact_e(y):
        M = max(1.0, _norm2(y))
        lo_b = 1.0
        if not in_int_K(y):
            lo, hi = 1.0, 2.0 * M + 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if in_int_K([yi / mid for yi in y]):
                    hi = mid
                else:
                    lo = mid
            lo_b = hi
        _, fmin = _golden_min(lambda b: 0.25 * b * (3.0 + phi([yi / b for yi in y])), lo_b, 2.0 * M + 1.0)
        v_lo = 0.25 * lo_b * (3.0 + phi([yi / lo_b for yi in y]))
        return min(v_lo, fmin)

    def U_sec10_1(y, xi):
        M = max(1.0, _norm2(y))
        tau = xi / 100.0
        N_int = int(math.ceil(1000.0 * (M**2) / (tau * xi)))
        n_steps = int(math.floor((2.0 * M + 1.0) / tau)) + 2
        best = float("inf")
        for s_idx in range(n_steps):
            b = 1.0 + s_idx * tau
            yb = [yi / b for yi in y]
            if not in_int_K(yb):
                continue
            ny = _norm2(yb)
            g_lin = _dot(q, yb)
            g_quad = 2.0 * sum(H_diag[i] * yb[i] * yb[i] for i in range(d)) * (N_int + 1) / (2.0 * N_int)
            g_c1 = 0.0
            if yb[0] > 1.2:
                k0 = int(math.floor(1.2 * N_int / yb[0])) + 1
                if k0 <= N_int:
                    cnt = N_int - k0 + 1
                    sum_t = (k0 + N_int) * cnt / (2.0 * N_int)
                    g_c1 = (2.0 * cliff * yb[0] * (yb[0] * sum_t - 1.2 * cnt)) / N_int
            g_c2 = 0.0
            if ny > 1.5:
                k0 = int(math.floor(1.5 * N_int / ny)) + 1
                if k0 <= N_int:
                    cnt = N_int - k0 + 1
                    sum_t = (k0 + N_int) * cnt / (2.0 * N_int)
                    g_c2 = (2.0 * cliff * ny * (ny * sum_t - 1.5 * cnt)) / N_int
            cost = 0.25 * b * (3.0 + g_lin + g_quad + g_c1 + g_c2)
            if cost < best:
                best = cost
        return best

    test_ys = [
        [0.0, 0.0, 0.0, 0.0],
        [1.8, 0.0, 0.0, 0.0],
        [1.2001, 0.5, 0.0, 0.0],
        [-0.9, 1.5, -0.5, 0.3],
        [2.0, 1.0, -1.0, 0.5],
        [15.0, 2.0, -1.0, 0.5],
    ] + [[rng.gauss(0.0, 1.0) * rng.uniform(0.3, 8.0) for _ in range(d)] for _ in range(10)]
    for xi in [0.1, 0.01]:
        for y in test_ys:
            ey = exact_e(y)
            assert 0.5 - 1e-12 <= ey <= max(1.0, _norm2(y)) + 1e-12
            Uy = U_sec10_1(y, xi)
            assert ey - 1e-9 <= Uy <= ey + xi + 1e-9
            checks += 1

    # Part B: 1D extreme cliff wall (up to 10^13) perspective ray-grid test
    for _ in range(1000):
        D = 10.0 ** rng.uniform(0.0, 3.0)
        s = rng.uniform(1.0, D)
        h_wall = 10.0 ** rng.uniform(-6.0, 13.0)
        q1 = rng.uniform(-0.25, 0.25)
        k1 = max(abs(q1) * 0.4, 1e-6)
        f1 = lambda x: q1 * x + k1 * x * x + h_wall * max(x - s, 0.0) ** 2
        g1 = lambda x: q1 + 2.0 * k1 * x + 2.0 * h_wall * max(x - s, 0.0)
        y = rng.uniform(-D, D) * 10.0
        rad = lambda b: b * (3.0 + f1(y / b)) / 4.0
        lo = max(1.0, -y if y < 0.0 else y / D)
        hi = 2.0 * max(1.0, abs(y))
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if g1(y / mid) * (y / mid) <= 3.0 + f1(y / mid):
                hi = mid
            else:
                lo = mid
        b_star = 0.5 * (lo + hi)
        val = rad(b_star)
        assert 0.5 <= val <= max(1.0, abs(y)) + 1e-10
        tau = rng.uniform(0.0001, 0.1)
        bg = (1.0 + tau) * b_star
        assert rad(bg) <= val + tau * (2.0 * max(1.0, abs(y))) + 1e-9
        checks += 1

    # Part C. Scalar steps from the first test in eq:cert-tests to the
    # inner inclusion of eq:sandwich. Outer containment is proved analytically.
    for dim in [1, 2, 5, 10]:
        lam = 1.0 / (2.0 * dim)
        a_fac = 1.0 - lam / 4.0
        for _ in range(500):
            phi_star = rng.uniform(-1.0, 0.0)
            e_star = 0.25 * (3.0 + phi_star)
            e_v = rng.uniform(e_star, e_star + lam / 32.0)
            b = rng.uniform(1.0, e_v / e_star)
            phi_vb = 4.0 * e_v / b - 3.0
            assert b <= 1.0 + lam / 16.0 + 1e-12
            assert phi_vb - phi_star <= lam / 8.0 + 1e-12
            assert a_fac * b <= 1.0 + 1e-12
            assert 1.0 - a_fac * b <= lam / 4.0 + 1e-12
            assert a_fac * b * phi_vb - phi_star < lam
            checks += 1

    # Check eq:minorant pointwise at sampled points for a max of affine functions.
    d_k, D_k, n_k, h0, xi_k = 6, 100.0, 1e4, 1e-4, 1e-7
    A_k = []
    for _ in range(20):
        row = [rng.gauss(0.0, 1.0) for _ in range(d_k)]
        nr = max(1.0, _norm2(row))
        A_k.append([ri / nr for ri in row])
    cc = [rng.uniform(0.5, 2.0) for _ in range(20)]
    e_kink = lambda y: max(_dot(row, y) + c_i for row, c_i in zip(A_k, cc))
    U_noisy = lambda y: e_kink(y) + rng.uniform(0.0, xi_k)
    for _ in range(200):
        U0 = [rng.gauss(0.0, 5.0) for _ in range(d_k)]
        X = [U0[i] + rng.gauss(0.0, 1.0) / n_k for i in range(d_k)]
        UX = U_noisy(X)
        l_vec, u_vec = [], []
        for i in range(d_k):
            Xp = list(X)
            Xp[i] += h0
            Xm = list(X)
            Xm[i] -= h0
            u_vec.append((U_noisy(Xp) - (UX - xi_k)) / h0)
            l_vec.append(((UX - xi_k) - U_noisy(Xm)) / h0)
            assert l_vec[-1] <= u_vec[-1] + 1e-12
        p_mid = [0.5 * (a + b) for a, b in zip(l_vec, u_vec)]
        omega = _norm2([0.5 * (b - a) for a, b in zip(l_vec, u_vec)])
        nX = _norm2(X)
        U0_sq = _dot(U0, U0)
        for _ in range(40):
            y = [rng.gauss(0.0, 1.0) for _ in range(d_k)]
            ny = _norm2(y)
            rad = D_k * (rng.uniform(0.0, 1.0) ** (1.0 / d_k))
            y = [yi * rad / ny for yi in y]
            L_val = (
                (UX - xi_k)
                + _dot(p_mid, [yi - xi_ for yi, xi_ in zip(y, X)])
                - omega * (D_k + nX)
                + (2.0 * _dot(U0, y) - U0_sq - D_k * D_k) / (2.0 * n_k)
            )
            assert L_val <= e_kink(y) + 1e-10
            checks += 1

    # Part D: Finite-d & asymptotic Section 10.4 margins + power-of-two A_last
    for dim in [1, 2, 10, 1000, 10**6]:
        log2_P = math.ceil(1024 + math.log2(dim))
        assert (388 * log2_P) > 0
        log_P = log2_P * math.log(2.0)
        log_D = 10.0 * log_P
        log_n = 128.0 * log_P
        ell = log_n
        log_Alast = 4.0 * log_P
        lam = 1.0 / (2.0 * dim)
        a_fac = 1.0 - lam / 4.0
        s = 1.0 / (16.0 * math.sqrt(ell))
        C = 4096.0 * math.sqrt(dim * ell)
        for A_ratio in [0.0, 1.0, 1e6]:
            lhs_coeff = (A_ratio + 7.0 + (1.0 / C) * (100.0 * (1.0 + 0.5 * A_ratio) + 80.0)) / 0.4
            assert lhs_coeff <= 100.0 * (1.0 + A_ratio)
        assert s * s < 1.0 <= 100.0 * dim
        log_test2 = (
            0.5 * math.log(dim)
            - math.log(a_fac)
            + math.log(2.0 - a_fac)
            + math.log(100.0)
            + log_Alast
            + math.log(1.0 + dim * math.exp(-log_Alast))
            - math.log(s)
        )
        assert log_test2 < log_D - 1000.0
        assert math.log(2.2 * dim + 2.0) - log_Alast < math.log(lam / 128.0) - 1000.0
        t1 = math.log(2.0 * math.sqrt(dim)) - log_n
        t2 = 2.0 * log_D - math.log(2.0) - log_n
        t3 = math.log(dim + 4.0 * dim * ell) - log_Alast
        assert max(t1, t2, t3) + math.log(3.0) < math.log(lam / 1e5) - 1000.0
        for log_inv_eta in [10.0, 1e4, 1e12, 1e30]:
            J = max(1.0, math.ceil(log_inv_eta / math.log(2.0 * dim)))
            assert J * (math.log(4.0) - 4.0 * log_n) < -100.0 * log_inv_eta - 100.0
            checks += 1
        # summing 388*log2(P) doublings of failure < n^{-5} plus n^{-10} stays << n^{-4}
        n_doub = 388 * log2_P
        assert math.log(n_doub) - 5.0 * log_n < -4.0 * log_n - 1000.0
        checks += 1

    print(f"[PASS] Suite 7 (Section 10 perspective quadrature, minorants & margins): {checks} checks")
    return checks


# ============================================================================
# SUITE 8: Theorems 1 & 2 -- Phase diagram, envelopes & critical alpha_c(p)
# ============================================================================
def test_suite_8_phase_diagram():
    checks = 0

    def theta(alpha, p):
        if math.isinf(p):
            return min(alpha, 0.5)
        if p >= 2.0:
            return min(alpha * p / (p + 2.0), 0.5)
        return min(alpha / 2.0, (alpha + 2.0 - 2.0 / p) / 3.0, 0.5)

    for idx in range(250):
        alpha = 0.01 + 2.49 * idx / 249.0
        lo = theta(alpha, 1.0)
        hi = theta(alpha, float("inf"))
        assert abs(lo - min(alpha / 3.0, 0.5)) < 1e-14
        assert abs(hi - min(alpha, 0.5)) < 1e-14
        for p in [1.0, 1.1, 1.2, 4.0 / 3.0, 1.5, 2.0, 3.0, 10.0, float("inf")]:
            val = theta(alpha, p)
            assert lo - 1e-14 <= val <= hi + 1e-14
            if alpha >= 1.5:
                assert abs(val - 0.5) < 1e-14
            checks += 1
        assert abs(theta(alpha, 2.0) - min(alpha / 2.0, 0.5)) < 1e-14
        assert abs(theta(alpha, 4.0 / 3.0) - min(alpha / 2.0, 0.5)) < 1e-14
        assert abs(theta(0.8, 2.0) - 0.4) < 1e-14 and 0.4 > 1.0 / 3.0

    # Exact rational grid verifying critical thresholds alpha_c(p) across 1/p in [0, 1]
    HALF = Frac(1, 2)
    ONE = Frac(1)
    for j in range(101):
        t = Frac(j, 100)  # t = 1/p
        alpha_c = max(ONE, 2 * t - HALF) if t >= HALF else t + HALF
        for i in range(1, 181):
            alpha = Frac(i, 100)
            if t >= HALF:
                rate = min(alpha / 2, (alpha + 2 - 2 * t) / 3, HALF)
            else:
                rate = min(alpha / (1 + 2 * t), HALF)
            assert (rate == HALF) == (alpha >= alpha_c)
            assert min(alpha / 3, HALF) <= rate <= min(alpha, HALF)
            checks += 1

    for p in [1.05, 1.15, 1.25, 1.32]:
        a_lo = 4.0 * (1.0 - 1.0 / p)
        a_hi = 2.0 / p - 0.5
        assert a_lo < a_hi
        a_mid = 0.5 * (a_lo + a_hi)
        mid_val = (a_mid + 2.0 - 2.0 / p) / 3.0
        assert mid_val < min(a_mid / 2.0, 0.5) - 1e-9
        checks += 1

    print(f"[PASS] Suite 8 (Theorems 1 & 2 phase diagram, envelopes & alpha_c(p)): {checks} checks")
    return checks


# ============================================================================
# SUITE 9: Section 11 (Theorem 8) -- Uniform constants as p -> 1^+
#          (including explicit C = 0 edge cases!)
# ============================================================================
def _dtri_exact(x, y):
    return (x - y) ** 2 / (x + y) if (x + y) != 0 else Frac(0)


def _clip_val(x, lo, hi):
    return max(lo, min(hi, x))


def test_suite_9_uniform_p_to_one():
    rng = random.Random(2026122311)
    checks = 0
    HALF = Frac(1, 2)
    ONE = Frac(1)

    # Part A: Exact rational mean-shift clipping (including decreases past 0 and dormant atoms)
    vals = [Frac(0), Frac(1, 100), Frac(1, 5), HALF, ONE]
    for base, a, b, x, y in product(vals, repeat=5):
        p = base + a - b
        q = base + x - y
        if p < 0 or q < 0:
            continue
        dz = _dtri_exact(a, x) + _dtri_exact(b, y)
        dp = _dtri_exact(p, q)
        clipped = _clip_val(x - a, -a, a) - _clip_val(y - b, -b, b)
        move = min(abs(clipped), p, abs(q - p))
        assert move * move <= 3 * dz * (a + b)
        assert move * move <= 3 * dp * p
        assert abs(q - p) - move <= 3 * (dz + dp)
        checks += 1

    # Part B: Cone slack, capped threshold s0 = min(s, D-1), T > 128, and eq:unif-params
    for d in (2, 9, 128, 10000):
        for k in (1e-12, 1e-7, 1.0 / math.log(2.0 * d)):
            dm = math.expm1(k / (1.0 + k) * math.log(d))
            D = 1.0 + dm
            assert 0.5 * k * math.log(d) <= dm <= math.e * k * math.log(d) + 1e-15
            assert D <= math.e + 1e-12
            for T in (129, 1024, 10**7):
                h = 1.0 / T
                for s in (200.0 * h * dm, 0.4, dm / 2.0, dm, 2.0 * dm):
                    if s <= 128.0 * h * dm or s > 0.5:
                        continue
                    s0 = min(s, dm)
                    assert s0 > 128.0 * h * dm
                    r = s0 / (8.0 * (s0 + dm))
                    S = min(6.0, 16.0 * D * math.sqrt(s / k))
                    assert h <= r <= 1.0 / 16.0 + 1e-15
                    assert S >= math.sqrt(h)
                    assert S * S / r <= 60000.0 * math.log(2.0 * d)
                    assert (1.0 - h) * 7.0 * s0 / 8.0 > h * dm
                    assert (1.0 - h) * (1.0 - r * D) - h * dm >= 0.5
                    checks += 1

    # Part C: Exact rational adversarial sweeps for Section 11.3 jump & variance costs
    # Explicitly test 1,000 C = 0 edge cases PLUS 2,500 positive-C cases!
    for trial_idx in range(3500):
        h = Frac(1, rng.randrange(129, 10000))
        r = Frac(1, rng.randrange(16, 100))
        if trial_idx < 1000:
            C = Frac(0)  # Explicit C = 0 edge case!
            q = Frac(rng.randrange(0, 500), 101)
            M = Frac(rng.randrange(1, 500), 101)
        else:
            C = Frac(rng.randrange(1, 500), 101)
            q = Frac(rng.randrange(0, 500), 101)
            M = Frac(rng.randrange(1, 500), 101)
        M_new = max(M, Frac(rng.randrange(1, 600), 101), abs(q - C) / 2)
        Cp = (1 - h) * C + h * q
        a = M / ((1 - h) * r * C + h * M)
        ap = M_new / ((1 - h) * r * Cp + h * M_new)
        assert r * Cp * max(Frac(0), ap / (1 - h) - a) <= 3 * (M_new - M + h * M)
        frac_val = h * q / ((1 - h) * C + h * M_new)
        assert 0 <= frac_val <= 3
        assert h * a * q <= M_new * frac_val / r
        assert (1 + frac_val) * (1 - h) * (C + h * M_new) <= Cp + h * M_new
        assert float(frac_val) <= 4.0 * math.log1p(float(frac_val)) + 1e-15
        checks += 1

    # Part D: Tangent extension of x log x below delta = S / (2m)
    for delta in (1e-6, 1e-3, 0.05):
        for t_ratio in (0.0, 0.01, 0.25, 0.5, 0.99, 1.0):
            x = t_ratio * delta
            fx = 0.0 if x == 0.0 else x * math.log(x)
            tan_x = delta * math.log(delta) + (math.log(delta) + 1.0) * (x - delta)
            assert 0.0 <= fx - tan_x + 1e-15 <= delta + 1e-15
            checks += 1

    # Part E: Poisson mean-shift identity G(q) - G(w) under incoming rate convention h * mu,
    # verifying exact leading linear term h * g_bar . sum((q_i - w_i) v_i^+) and affine cancellation in 2nd diffs.
    for h_lin in (Frac(1, 256), Frac(1, 1024)):
        L_huge = 10**12
        a_lin = Frac(1, 2**17)
        base_mean = Frac(1, 64)
        for w_lin, q_lin in ((Frac(0), Frac(1, 256)), (Frac(1, 128), Frac(3, 256)), (Frac(1, 10), Frac(0))):
            # For H_l(t, y) = L * y_1 on atom v_1^+ = (1, e_1), G(mu) = L * a * ((base_mean + h * mu) / a)
            def G_lin(mu):
                rate = (base_mean + h_lin * mu) / a_lin
                return L_huge * a_lin * rate
            inc = G_lin(q_lin) - G_lin(w_lin)
            assert inc == (q_lin - w_lin) * h_lin * L_huge
            assert inc != (q_lin - w_lin) * L_huge
            checks += 1

    # Curved perspective H_l(t, y) = t * F(y/t) + L * y_1 with huge affine slope L = 1e9 (2D truncated Poisson sum)
    L_aff = 1e9
    h_curv = 1.0 / 256.0
    a_c = (0.01, 0.015)
    base_c = (0.05, 0.04)  # (1-h) r C
    B_tr_t, B_tr_y = 0.85, 0.02

    def eval_G_and_gbar(mu_vec):
        lam_c = [(base_c[i] + h_curv * mu_vec[i]) / a_c[i] for i in range(2)]
        K_c = 36
        ps_c = [[math.exp(-l_i) * (l_i ** k) / math.factorial(k) for k in range(K_c)] for l_i in lam_c]
        G_val = 0.0
        g_t_bar = 0.0
        g_y_bar = 0.0
        for k0 in range(K_c):
            p0 = ps_c[0][k0]
            if p0 < 1e-16:
                continue
            for k1 in range(K_c):
                pr = p0 * ps_c[1][k1]
                if pr < 1e-16:
                    continue
                t_val = B_tr_t + k0 * a_c[0] + k1 * a_c[1]
                y_val = B_tr_y + k0 * a_c[0] - k1 * a_c[1]  # v_0 = +1, v_1 = -1
                u_val = y_val / t_val
                # Smooth residual F(u) = 0.5 * u^2 => H(t, y) = y^2 / (2t), H_l = y^2/(2t) + L * y
                H_nl = 0.5 * (y_val * y_val) / t_val
                G_val += pr * (H_nl + L_aff * y_val)
                # grad H_l = (-0.5 u^2, u + L)
                g_t_bar += pr * (-0.5 * u_val * u_val)
                g_y_bar += pr * (u_val + L_aff)
        return G_val, (g_t_bar, g_y_bar)

    w_c = (0.2, 0.3)
    q_c = (0.35, 0.1)
    Gw, (gt_w, gy_w) = eval_G_and_gbar(w_c)
    Gq, _ = eval_G_and_gbar(q_c)
    # v_0^+ = (1, +1), v_1^+ = (1, -1)
    dq0, dq1 = q_c[0] - w_c[0], q_c[1] - w_c[1]
    lin_term = h_curv * (gt_w * (dq0 + dq1) + gy_w * (dq0 - dq1))
    rem = abs((Gq - Gw) - lin_term)
    bound_scale = h_curv * (a_c[0] * abs(dq0) + a_c[1] * abs(dq1)) + (h_curv ** 2) * ((abs(dq0) + abs(dq1)) ** 2)
    # The affine term cancels even at L_aff = 1e9.
    assert rem <= 5.0 * bound_scale + 1e-6
    checks += 1

    print(f"[PASS] Suite 9 (Section 11 uniform p->1^+ cone core, affine shift, C=0): {checks} checks")
    return checks


# ============================================================================
# SUITE 10: Section 12 (Theorem 9 & Corollary 12.1) -- Ordered maximum D_gamma
#           and multi-group correlated reused sparse blocks
# ============================================================================
def _ordered_max_eval(scores, derivs, gamma):
    """Evaluate D_gamma(s_1, ..., s_b; 0), directional slope, and curvature."""
    t = 0.0
    g = 0.0
    curv = 0.0
    for s_val, s_der in zip(reversed(scores), reversed(derivs)):
        diff = s_val - t
        if diff >= 0.0:
            a = 1.0
            curv = 0.0
            g = s_der
            t = s_val + gamma
        else:
            a = math.exp(diff / gamma)
            curv = (1.0 - a) * curv + a * ((s_der - g) ** 2) / gamma
            g = a * s_der + (1.0 - a) * g
            t = t + gamma * a
    return t, g, curv


def test_suite_10_ordered_max_and_reused_blocks():
    rng = random.Random(2026122312)
    checks = 0

    # Part A: Ordered maximum D_gamma exact suffix omission, curvature <= 4/gamma, C^1 across s=t
    for n in (2, 3, 7, 20, 100, 1024):
        step = 1.0 / (64.0 * n)
        for _ in range(80):
            i = rng.randrange(n)
            scores = [
                0.5 - (j + 1) / (8.0 * n) + rng.uniform(-1.0, 1.0) / (128.0 * n)
                if j >= i
                else rng.uniform(-1.0, 1.0)
                for j in range(n)
            ]
            derivs = [rng.choice((-1.0, 1.0)) for _ in scores]
            assert _ordered_max_eval(scores, derivs, step) == _ordered_max_eval(scores[: i + 1], derivs[: i + 1], step)
            for arr in (scores, [-1.0] * n, [step * rng.uniform(-7.0, 1.0) for _ in scores]):
                t, g, curv = _ordered_max_eval(arr, derivs, step)
                hi = max(0.0, max(arr))
                assert hi <= t + 1e-11 and t <= hi + n * step + 1e-11
                assert abs(g) <= 1.0 + 1e-12 and 0.0 <= curv <= 4.0 / step + 1e-9
            checks += 1
    # Exact tie C^1 derivative check at s_1 == t_2 (with s_2 = 2.0 - gamma >= 1.0 > 0)
    for gamma in (0.01, 0.25, 1.0):
        t0, g0, _ = _ordered_max_eval([2.0, 2.0 - gamma], [1.0, -1.0], gamma)
        eps = 1e-6
        tp, _, _ = _ordered_max_eval([2.0 + eps, 2.0 - gamma - eps], [1.0, -1.0], gamma)
        tm, _, _ = _ordered_max_eval([2.0 - eps, 2.0 - gamma + eps], [1.0, -1.0], gamma)
        assert abs((tp - tm) / (2.0 * eps) - g0) < 1e-4
        assert abs(t0 - (2.0 + gamma)) < 1e-12 and abs(g0 - 1.0) < 1e-12
        checks += 1
    # Asymmetric witness: earlier smaller score still receives positive weight
    assert _ordered_max_eval([-1.0, 1.0], [1.0, 0.0], 0.5)[1] > 0.0
    checks += 1

    # Part B: Exact rational 3-group correlated reused sparse blocks (Section 12.3)
    m, b = 64, 2
    n_tot = 2 * m * b
    groups = []
    for r in range(3):
        cols = []
        for i in range(b):
            v = [Frac(0)] * n_tot
            for j in range(m):
                sign = 1 if (j & (1 << r)) == 0 else -1
                if r == 1 and j == 0:
                    sign *= -1
                v[i * m + j] = Frac(sign)
            cols.append(v)
        groups.append(cols)
    basis = []

    def E_proj(r, vec):
        w = vec[:]
        for u in basis[: r * b]:
            coeff = _dot(u, vec) / _dot(u, u)
            w = [a - coeff * x for a, x in zip(w, u)]
        return w

    for r, grp in enumerate(groups):
        for x in grp:
            u = E_proj(r, x)
            assert _dot(u, u) > Frac(m, 2) and all(_dot(u, a) == 0 for a in basis)
            basis.append(u)
            checks += 1

    eps0 = Frac(1, 2**20)
    y_cmp = [sum(eps0**r * sum(g[j] for g in grp) for r, grp in enumerate(groups)) for j in range(n_tot)]
    for r in range(3):
        z_r = [w / (eps0**r) for w in E_proj(r, y_cmp)]
        assert max(abs(w) for w in z_r) < 2
        assert min(_dot(g, z_r) / m for g in groups[r]) > Frac(7, 8)
        v = [Frac(rng.randrange(-4, 5), 4) for _ in range(n_tot)]
        for l in range(r + 1, 3):
            Erv = E_proj(r, v)
            Elv = E_proj(l, v)
            w = [vi - (erv - elv) for vi, erv, elv in zip(v, Erv, Elv)]
            assert E_proj(r, w) == Elv
            assert all(_dot(E_proj(r, w), g) == 0 for g in groups[r])
            assert _dot(w, w) <= _dot(v, v)
            assert max(abs(t) for t in w) <= 1.0 + 16.0 * math.sqrt(l - r)
            checks += 1
        g0 = groups[r][0]
        off = [Frac(0) if gi else x for gi, x in zip(g0, v)]
        coeff = -_dot(g0, E_proj(r, off)) / _dot(g0, E_proj(r, g0))
        adj = [x + coeff * t for x, t in zip(off, g0)]
        assert _dot(g0, E_proj(r, adj)) == 0
        checks += 1

    # Part C: Fourth-power z_j >= 4 bound, inter-group discounts, and Euclidean-capped H(z)
    for k in range(1, 40):
        coeff = [rng.random() for _ in range(k)]
        nc = _norm2(coeff)
        coeff = [2.0 * x / nc for x in coeff]
        z_sum = sum(coeff)
        if z_sum >= 4.0:
            second = sum((x * y) ** 2 for idx_a, x in enumerate(coeff) for y in coeff[idx_a + 1 :])
            assert z_sum**4 <= 16.0 * k * k * second + 1e-9
        assert 3.0 * (float(eps0) ** (2 * k)) + 192.0 * (1.0 + math.sqrt(k)) * (float(eps0) ** k) <= 1.0 / 64.0
        for W in (0.0, 1.0, 4.0, 8.0, 16.0, 1e9):
            assert (float(eps0) ** k) * (0.5 * (float(eps0) ** k) + W + 0.5) <= (W + 1.0) / 64.0
        checks += 1
    for excess in (1, 10, 100, 10**5):
        assert 4.0 * math.sqrt(16.0 + excess) - 8.0 >= 8.0
    assert Frac(4) + Frac(3) + Frac(1, 64) - Frac(1, 16) < 2 * Frac(4) - Frac(1)
    checks += 2

    # Part D: Dense & sparse two-branch comparison for eq. (multigroup-dom)
    # 1. Exact rational witness for the necessity of the barrier branch at b = 8, R = 9/2, W = 4:
    b_w = 8
    R_w = Frac(9, 2)
    W_w = R_w - Frac(1, 2)
    score_only = Frac(3, 8) - Frac(1, 64 * b_w) - Frac(1, 16) - Frac(1, 64)
    assert W_w == 4
    assert score_only == Frac(151, 512) < (W_w + 1) / 8
    assert W_w - Frac(1, 16) == Frac(63, 16) >= (W_w + 1) / 8
    checks += 1
    # 2. Exact rational sweep over 8,193 points W in [0, 8] for two-branch bound:
    for j_w in range(8193):
        W_q = Frac(j_w, 1024)
        assert max(Frac(9, 32), W_q - Frac(1, 16)) >= (W_q + 1) / 8
        checks += 1
    for b_q in (1, 2, 8, 64, 1024):
        assert Frac(19, 64) - Frac(1, 64 * b_q) >= Frac(9, 32)
        # 3. Sparse three-branch verification (W >= 1; W < 1 & H >= 4; W < 1 & H < 4):
        sparse_score_lb = Frac(3, 8) - Frac(1, 128 * b_q) - Frac(1, 16) - Frac(2, 64)
        assert sparse_score_lb > Frac(1, 4)  # >= (W + 1) / 8 for all W < 1
        assert Frac(2 * 4 - 1) - Frac(1, 64) > Frac(6)  # > (W + 1) / 8 for W < 1, H >= 4
        checks += 1

    print(f"[PASS] Suite 10 (Section 12 ordered max D_gamma, two-branch & reused sparse blocks): {checks} checks")
    return checks


# ============================================================================
# SUITE 11: Section 13 (Theorem 10) -- Predictable sign bound on B_1^d & simplex
#           (guarded predictable weights, Taylor p-moment, W >= 8 exact ties)
# ============================================================================
def test_suite_11_simplex_lower_bound():
    rng = random.Random(2026122313)
    checks = 0
    ONE = Frac(1)

    # Part A: Exact rational guarded predictable multiplicative weights
    n, m, N_steps = 64, 16, 12
    lam = Frac(1, 4)
    w = [ONE] * n
    total = [Frac(0)] * n
    barrier = Frac(2)  # lowered cutoff to exercise coordinate freezing
    frozen = Frac(0)
    guard_triggered = False
    for _ in range(N_steps):
        if sum(w) > 2 * n:
            guard_triggered = True
        if guard_triggered:
            active = [Frac(0)] * n
        else:
            active = [a if a < barrier else Frac(0) for a in w]
        s = [ONE if j == 0 else Frac(rng.choice((-1, 1))) for j in range(n)]
        z = [Frac(4, n) * a * b for a, b in zip(active, s)]
        g = [b / 4 for b in s]
        assert _dot(z, g) == sum(active) / n
        assert _dot(z, z) <= Frac(m, n * n) * barrier * sum(active)
        if not guard_triggered:
            assert _dot(z, z) <= Frac(2 * m, n) * barrier
        w = [a + lam * x * b for a, x, b in zip(w, active, s)]
        total = [a + b for a, b in zip(total, z)]
        assert total == [(a - 1) * Frac(4, n) / lam for a in w]
        now = sum(x for x in w if x >= barrier)
        assert now >= frozen
        frozen = now
        checks += 1
    assert frozen > 0

    # Part A2: Global-freeze witness (N = 1024, lam = 1/1024, all +1 signs)
    # Verifies average weight first exceeds 2 at index 712 (below individual cap B), where
    # total mass and active mass differ. Only active mass is used in the norm bound.
    w_glob = ONE
    freeze_idx = None
    for idx_g in range(1, 1025):
        if w_glob > 2:
            freeze_idx = idx_g
            break
        w_glob *= Frac(1025, 1024)
    assert freeze_idx == 712 and 2 < w_glob < 2**20
    active_g = Frac(0) if w_glob > 2 else w_glob
    assert (2**20) * w_glob > 2**21 and active_g == 0
    assert (2**20) * active_g <= 2**21
    checks += 1

    # Full n=64 guarded process where the global freeze triggers mid-run.
    w_tr = [ONE] * n
    barrier_hi = Frac(100)  # high individual cap so global average > 2 triggers first
    glob_frozen = False
    for _ in range(12):
        if sum(w_tr) > 2 * n:
            glob_frozen = True
        active_tr = [Frac(0)] * n if glob_frozen else [a if a < barrier_hi else Frac(0) for a in w_tr]
        s_tr = [ONE] * n  # all +1 to guarantee global freeze
        z_tr = [Frac(4, n) * a * b for a, b in zip(active_tr, s_tr)]
        assert sum(active_tr) <= 2 * n
        assert _dot(z_tr, z_tr) <= Frac(m, n * n) * barrier_hi * sum(active_tr) <= Frac(2 * m, n) * barrier_hi
        w_tr = [a + lam * x * b for a, x, b in zip(w_tr, active_tr, s_tr)]
        checks += 1
    assert glob_frozen and sum(w_tr) > 2 * n

    # Verify global guard bound ||z_i||_2^2 <= (m/d^2)*B*sum(active) <= 2^{21} => ||z_i||_2 <= 2^{10.5} < 2^{20}
    for d_val in (100, 10**4, 10**8):
        for m_val in (10, 50, min(d_val, 5000)):
            B_val = (2**20) * (d_val / m_val)
            sum_active_max = 2.0 * d_val
            norm2_sq = (m_val / (d_val * d_val)) * B_val * sum_active_max
            assert abs(norm2_sq - (2**21)) < 1e-6
            assert math.sqrt(norm2_sq) < (2**20)
            checks += 1

    # Part B: Taylor p-th moment inequality E[(1 + lam * sigma)^p] <= 1 + p(p-1) lam^2
    for p in (1.0, 1.01, 1.1, 1.25, 1.5, 1.75, 2.0):
        for lam_val in (0.0, 1e-6, 1e-4, 2.0 ** (-12), 2.0 ** (-10)):
            lhs = 0.5 * ((1.0 + lam_val) ** p + (1.0 - lam_val) ** p)
            rhs = 1.0 + p * (p - 1.0) * (lam_val ** 2)
            assert lhs <= rhs + 1e-15
            checks += 1

    # Part C: Projected sign slopes orthogonality (exact enumeration on 4 coords)
    past = [ONE, Frac(2), -ONE, Frac(0)]
    for s in product((-ONE, ONE), repeat=4):
        b_coef = _dot(s, past) / _dot(past, past)
        g_proj = [x - b_coef * y for x, y in zip(s, past)]
        assert _dot(g_proj, past) == 0 and _dot(g_proj, g_proj) <= _dot(s, s)
        assert _dot(g_proj, [10**6 * z_c + 1 for z_c in past]) == sum(g_proj)
        checks += 1

    # Part D: Adversarial W >= 8 ordered-maximum truncation & UNMASKED EXACT-TIE full-gradient check
    def _ordered_max_full_grad(scores, gamma):
        """Return (t, grad_vec) of D_gamma(scores; 0) w.r.t. every score coordinate."""
        t = 0.0
        grad = [0.0] * len(scores)
        for idx_s in range(len(scores) - 1, -1, -1):
            s_val = scores[idx_s]
            diff = s_val - t
            if diff >= 0.0:
                grad = [0.0] * len(scores)
                grad[idx_s] = 1.0
                t = s_val + gamma
            else:
                a = math.exp(diff / gamma)
                one_m = 1.0 - a
                for j_g in range(idx_s + 1, len(scores)):
                    grad[j_g] *= one_m
                grad[idx_s] = a
                t = t + gamma * a
        return t, grad

    def J_tau(s_val, t_val, tau=1.0 / 32.0):
        u = _clip_val((s_val - t_val) / tau, 0.0, 1.0)
        val = u * s_val + (1.0 - u) * t_val - 0.5 * tau * u * u
        return val, u, 1.0 - u

    for N_ord in (4, 8, 20, 64):
        gamma = 1.0 / (64.0 * N_ord)
        for trial in range(250):
            i = rng.randrange(N_ord)  # retained indices are 0..i (1-based: 1..i+1)
            W = rng.choice((8.0, 8.001, 12.5, 100.0, 1e5))
            omit_cap = 0.5 + (W + 0.5) / (1024.0 * N_ord)
            omitted = [rng.uniform(-5.0, omit_cap) for _ in range(N_ord - i - 1)]
            d_omit = [rng.uniform(-2.0, 2.0) for _ in omitted]
            # Compute exact suffix aggregate t_{i+1}^full (right after omitted suffix)
            t_suf, g_suf, _ = _ordered_max_eval(omitted, d_omit, gamma)
            mode = trial % 4
            if mode == 0:
                # Case (b): every retained score strictly below running full aggregate -> W dominates
                retained = [rng.uniform(-2.0, t_suf - 1e-4) for _ in range(i + 1)]
            elif mode == 1:
                # Case (a) strict: a retained score exceeds t_suf + 0.5
                retained = [rng.uniform(-2.0, W + 2.0) for _ in range(i + 1)]
                k_hit = rng.randrange(i + 1)
                retained[k_hit] = max(W + 0.5, t_suf + 1.0)
            elif mode == 2:
                # Case (a) EXACT TIE: construct retained score k_hit with s_{k_hit} == t_{k_hit+1}^full!
                retained = [rng.uniform(-1.0, t_suf - 0.01) for _ in range(i + 1)]
                k_hit = rng.randrange(i + 1)
                # Compute exact full aggregate right after k_hit (indices k_hit+1 .. N_ord-1)
                suf_after_k = retained[k_hit + 1 :] + omitted
                t_after_k, _, _ = _ordered_max_eval(suf_after_k, [0.0] * len(suf_after_k), gamma)
                retained[k_hit] = t_after_k  # EXACT TIE!
            else:
                # Random mix around W
                retained = [rng.uniform(-3.0, W + 3.0) for _ in range(i + 1)]
            d_ret = [rng.uniform(-2.0, 2.0) for _ in retained]
            d_W = rng.uniform(-2.0, 2.0)

            s_full = retained + omitted
            d_full = d_ret + d_omit
            tf, gf, _ = _ordered_max_eval(s_full, d_full, gamma)
            tt, gt, _ = _ordered_max_eval(retained, d_ret, gamma)
            # In Case (a) (modes 1 and 2), verify full coordinate gradient directly BEFORE outer J_tau
            # so W cannot mask an erroneous reset derivative!
            if mode in (1, 2):
                tf_g, grad_full = _ordered_max_full_grad(s_full, gamma)
                tt_g, grad_trunc = _ordered_max_full_grad(retained, gamma)
                assert abs(tf_g - tt_g) < 1e-12
                assert max(abs(a - b) for a, b in zip(grad_full[: i + 1], grad_trunc)) < 1e-12
                assert all(x == 0.0 for x in grad_full[i + 1 :])
            Ff, u_f, v_f = J_tau(tf, W)
            Ft, u_t, v_t = J_tau(tt, W)
            grad_Ff = u_f * gf + v_f * d_W
            grad_Ft = u_t * gt + v_t * d_W
            assert abs(Ff - Ft) < 1e-12
            assert abs(grad_Ff - grad_Ft) < 1e-12
            assert Ff > 1.0 / 64.0 + 1.0  # strict positive constant gap over F(u) <= 1/64
            checks += 1

    # Part E: Scaling check for eq:simplex-sharp-lb at p = 1, N = d^theta (0 < theta < 1/2)
    C0 = 1e4
    for a_deg in (1.0, 3.0, 10.0):
        for theta in (0.1, 0.25, 0.4, 0.48):
            log_d = 500.0 * math.log(10.0)
            U_val = math.log(1e8) + (a_deg + 5.0) * log_d
            log_N = theta * log_d
            log_m = math.log(C0) + 2.0 * log_N + math.log(U_val)
            assert log_m < log_d
            H_val = 1.0 + (log_d - log_m)
            # N = exp(log_N) >> H_val, so min(N, H) = H_val and H_val / U_val = Theta_{theta, a}(1)
            ratio = H_val / U_val
            assert ratio > (1.0 - 2.0 * theta) / (2.0 * (a_deg + 5.0))
            checks += 1

    print(f"[PASS] Suite 11 (Section 13 simplex and one-ball sign bound, global freeze & unmasked ties): {checks} checks")
    return checks


def test_suite_12_fits_and_width():
    checks = 0
    # Use a complete finite product space for the two sign groups and
    # the intermediate thinning. Each atom has its actual probability.
    for n in (1, 2, 3):
        lam = 1 / (32 * math.sqrt(n))
        th = 8 * lam
        labels = 2*n+1
        gram = [[0.]*labels for _ in range(labels)]
        diag = [0.]*(2*n)
        for signs in product((-1, 1), repeat=2*n):
            for retained in (0,1):
                pr = (1 if retained else 63) / (64*2**(2*n))
                w = 1.
                row = []
                for j, sign in enumerate(signs):
                    if j == n:
                        row.append(w*(64*retained-1))
                        w *= 64*retained
                    dw = w*sign*th
                    diag[j] += pr*(-sign/lam)*dw
                    row.append(dw/th)
                    w += dw
                gram = _mat_add(gram,_mat_scale(_outer(row,row),pr))
        assert all(abs(v+8)<1e-11 for v in diag)
        assert all(gram[i][i] >= 1-1e-12 for i in range(labels))
        assert all(abs(gram[i][j]) < 1e-11 for i in range(labels) for j in range(i))
        checks += 1

    # At zero proximal residual, spread the unseen component over the
    # active normals. A direct truncation would change the subgradient.
    for masses in ((0.,0.,0.),(.1,.3,.6),(.5,0.,.1)):
        vecs = [[1.,0.],[0.,.4],[-.3,0.]]
        x = _matvec(_transpose(vecs),masses)
        M = _dot(masses,list(map(_norm2,vecs)))
        repl = [[_norm2(v)*a/M if M else 0 for a in x] for v in vecs]
        assert all(_norm2(v)<=_norm2(w)+1.e-14 for v,w in zip(repl,vecs))
        assert _norm2([a-b for a,b in zip(x,_matvec(_transpose(repl),masses))])<1.e-12
        checks += 1

    # A low-leverage three-column span. Delete rows before correcting
    # the sign slope. Check that all earlier pairings are preserved.
    d = 2048
    rows = [[1., (-1.)**i, (-1.)**(i//2)] for i in range(d)]
    rng = random.Random(75231)
    for cols, lost in product((1,2,3), (0,1,3,5)):
        U = [[z/math.sqrt(d) for z in row[:cols]] for row in rows]
        z = [rng.choice((-1.,0.,1.)) for _ in rows]
        UE = [[0.]*cols if i < lost else v for i,v in enumerate(U)]
        gram = _matmul(_transpose(UE),UE)
        assert _sym_mineig(gram) >= .99
        proj = _matvec(_transpose(U), z)
        h = _matvec(UE,_matvec(_sym_inv(gram),proj))
        assert _norm2(h) <= 2*_norm2(proj)+1e-12 and all(v == 0 for v in h[:lost])
        assert _norm2(_matvec(_transpose(U),[a-b for a,b in zip(z,h)])) < 1e-10
        checks += 1

    # Dimensionless variable y/c_*. divide the score by B*c_*^2.
    for rho, sign in product((1.01,1.5,2),(-1.,0.,1.)):
        def value(x):
            return 32*x*x + rho*_clip_c(x)**2 + sign*_clip_c(x)
        def slope(x):
            return 64*x + (2*rho*_clip_c(x)+sign)*_clip_c_prime(x)
        for y in (-9,-2.001,-2,-1.4,-1,0,.99,1,1.5,2,3,10):
            eps = 1e-5
            curv = (slope(y+eps)-slope(y-eps))/(2*eps)
            assert 32 <= curv <= 128
            cap = 256
            v = min(cap,max(-cap,slope(y)))
            x, _ = _golden_min(lambda s:value(s)-v*s,-15,15)
            dual = v*x-value(x)
            box = max(-4,min(4,y))
            assert abs((v*y-dual)-(value(box)+cap*abs(box-y))) < 1e-8
            checks += 1

    for bits in range(1,10):
        h = Frac(1,8**(bits-1))
        k = h/8
        for q, expected in ((5,Frac(3,14)),(9,Frac(1,7))):
            D = h*q/8
            t = (3*h*h/8-k*D)/(h-k)-h/8
            assert t == expected*h and 0 <= t < D-h/4
            assert h*t + (h+k)*h/8 + k*(D-t-h/4) == 3*h*h/8
            assert (h-k)/(h/4)*4/16 <= 1
            checks += 1
    for Q in range(1,130):
        # Infinite tail after ceil(log2 Q) is geometric.
        j = (Q-1).bit_length()
        assert j + Q*2.**(1-j) <= 2+math.log2(Q)+1e-13
        centers = [Frac(2*i+1,2*Q) for i in range(Q)]
        for target in (Frac(1,193),Frac(1,2),Frac(997,1000)):
            lo = max([0]+[x for x in centers if x<target])
            hi = min([1]+[x for x in centers if x>=target])
            assert hi-lo <= Frac(1,Q)
        checks += 1
    print(f"[PASS] Suite 12 (restriction, slope fitting, interval and cut bounds): {checks} checks")
    return checks


def _check_projected_budget(T, rng):
    """Test eq:opt and eq:slack with enough precision to resolve rho**2/D."""
    checks = 0
    with localcontext() as ctx:
        ctx.prec = 96
        zero, one = Decimal(0), Decimal(1)
        tol = Decimal("1e-64")
        scaled_tol = Decimal("1e-16")

        def norm(x):
            return _dot(x, x).sqrt()

        # Recompute even the coefficients at high precision.
        a, A = [], []
        for i in range(T):
            a.append(1 + (1 + a[-1]**2).sqrt() if i else Decimal(2))
            A.append((A[-1] if i else zero) + a[-1])
        k = (1 + (1 + 4*A[-1]).sqrt()) / 2
        D = k*k
        c, R = D/(D-1), 1/(2*(D-1))
        b = [1 - (Ai-ai/2)/D for Ai, ai in zip(A, a)]
        kap = [x/(2*y) for x, y in zip(a, a[1:]+[k])]
        h = [one]*(T-1) + [1+kap[-1]]
        rho_max = 1/(80000*D**4*512)
        assert tol < scaled_tol*rho_max**2/D

        def projected_gap(lam, linear, u, start):
            def grad(x):
                return [l*z + v for l, z, v in zip(lam, x, linear)]

            def val(x):
                return (_dot(x, grad(x)) + _dot(x, linear))/2

            gu = grad(u)
            q = [v-z for v, z in zip(u, gu)]
            y = w = p = [zero]*len(u)
            residuals, steps, sums = [], [], []
            for i in range(T):
                x = start if not i else [(A[i-1]*l-a[i]*v)/A[i] for l, v in zip(p, w)]
                assert norm(x) < 1
                t = [a[i]*z for z in grad(x)]
                trial = [z-b[i]*v for z, v in zip(y, t)]
                radius = max(one, norm(trial))
                yp = [z/radius for z in trial]
                step = [(z-v)/b[i] for z, v in zip(y, yp)]
                r = [v-z for z, v in zip(step, t)]
                w = [v+z for v, z in zip(step, w)]
                p = [z-v/a[i] for z, v in zip(x, step)]
                y = yp
                assert _dot(w, r) + tol >= c*norm(r)
                residuals.append(r)
                steps.append(step)
                sums.append(w)

            shifted = [v+2*x/D for v, x in zip(y, start)]
            assert norm([t-(1-1/k)*l+v/k for t, l, v in zip(shifted, p, w)]) < tol
            rhs = _dot(q, q)/2 + 2*_dot(grad(start), start)
            for i, r in enumerate(residuals):
                rhs -= h[i]*(_dot(sums[i], r)+_dot(q, r)) + _dot(r, r)/2
                if i+1 < T:
                    rhs += kap[i]*(_dot(r, steps[i+1])+_dot(r, residuals[i+1]))
                else:
                    rhs += kap[i]**2*_dot(r, r)/2
            assert D*(val(shifted)-val(u)+_dot(gu, gu)/2) <= rhs + tol
            correction = 2*norm(start)/D
            if norm(y) > 1-correction:
                shifted = [x-correction*v/norm(y) for x, v in zip(shifted, y)]
            assert norm(shifted) <= 1 + tol
            return val(shifted)-val(u)

        # Compare against an independent diagonal trust-region solve.
        # The shifted recurrence is for T > 1. Suite 15 uses the one-step rule.
        for scale, shift in product((0., .01, .2, 1., 4., 100., 1.e5), (False, True)):
            lam = [Decimal(str(rng.uniform(.02, 1))) for _ in range(4)]
            linear = [Decimal(str(scale*rng.uniform(-1, 1))) for _ in lam]

            def point(mu):
                return [-z/(mu+r) for r, z in zip(lam, linear)]

            lo, hi = zero, 1+norm(linear)
            if norm(point(zero)) <= 1:
                hi = zero
            else:
                for _ in range(290):
                    mid = (lo+hi)/2
                    if norm(point(mid)) > 1:
                        lo = mid
                    else:
                        hi = mid
            u = point(hi)
            alpha = one/128
            rho = min(R*alpha/2048, rho_max) if shift and T > 1 else zero
            start = [-rho if linear[0] >= 0 else rho, zero, zero, zero]
            gap = projected_gap(lam, linear, u, start)
            if rho:
                scaled = D*(gap-R)/rho**2
                assert scaled <= 2 + scaled_tol
                gs = [v+l*z for v, l, z in zip(linear, lam, start)]
                if R/3 < norm(gs) < 12*D and _dot(gs, start) <= -alpha*rho*norm(linear)+rho**2:
                    assert scaled <= -6 + scaled_tol
            else:
                assert gap <= R + tol
            checks += 1

        if T > 1:
            # Sharp affine loss f(x) = -2 R x[0], with unshifted y_T = e_1/2.
            # Choose the first component so g_s.s = -10 rho^2. Omitting the
            # translation 2s/D would change the scaled residual from -20 to 0.
            rho = rho_max
            s1 = 10*rho**2/(2*R)
            start = [s1, (rho**2-s1**2).sqrt()]
            gap = projected_gap([zero, zero], [-2*R, zero], [one, zero], start)
            assert abs(D*(gap-R)/rho**2 + 20) < scaled_tol
            checks += 1
    return checks


def test_suite_13_euclidean_budget():
    checks = 0
    rng = random.Random(41206)
    prev = None
    for T in list(range(1,21)) + [32,100,256,1000]:
        a, A = [], []
        for i in range(T):
            a.append(2. if not a else 1+math.hypot(1,a[-1]))
            A.append((A[-1] if A else 0)+a[-1])
            assert math.isclose(a[-1]**2, 2*A[-1], rel_tol=1e-12)
        k = (1+math.sqrt(1+4*A[-1]))/2
        D = k*k
        c, R = D/(D-1), 1/(2*(D-1))
        if T == 1:
            assert R == 1/6
        elif T <= 20:
            assert prev/R >= 1+1/(4*T)
        prev = R
        b = [1-(A[i]-.5*a[i])/D for i in range(T)]
        kap = [x/(2*y) for x,y in zip(a, a[1:]+[k])]
        h = [1.]*(T-1)+[1+kap[-1]]
        assert math.isclose(_dot(a,h),D-1,rel_tol=1e-12)
        v = [rng.uniform(0,1) for _ in a]
        def tridiagonal(v):
            u = v[:]
            u[-1] -= kap[-1]**2*v[-1]
            for i in range(1,T):
                u[i] -= kap[i-1]*v[i-1]
                u[i-1] -= kap[i-1]*v[i]
            return u
        assert max(abs(x-y) for x,y in zip(tridiagonal(a),h)) < 1e-10
        energy = sum(x*y*y/z for x,y,z in zip(h,v,a))
        energy += sum(kap[i]*a[i]*a[i+1]*(v[i]/a[i]-v[i+1]/a[i+1])**2
                      for i in range(T-1))
        assert math.isclose(energy,_dot(v,tridiagonal(v)),abs_tol=1e-10)
        assert energy >= _dot(h,v)**2/(D-1)-1e-10
        C = [c*c/(2*D-k)]
        for x in reversed(a):
            C.insert(0,C[0]/(1-1/x))
        G = [math.sqrt(x/y) for x,y in zip(C,a+[k])]
        assert abs(sum((x/y)**2 for x,y in zip(C,G))-c*c) < 1e-10
        assert math.isclose(C[-1]-G[-1]**2/2-(c-1)**2/2,R,rel_tol=1e-11)
        for Tt in (1.e-4,.002,.01):
            t = Tt/T
            beta, rho = 1-64*Tt*Tt,1024*Tt*Tt
            g = [(1-rho)*beta*y for y in G]
            B = [(1-rho)*beta**2*x for x in C]
            alpha = [0.]*(T+1)
            for i in reversed(range(T+1)):
                alpha[i] = 5*t*g[i]+(alpha[i+1] if i<T else 0.)
                assert alpha[i] <= 10*(T+1)*t*g[i]
            for i in range(T):
                assert B[i]-B[i+1]-g[i]**2 > 3*t*alpha[0]*g[i]
                assert alpha[i]-alpha[i+1] >= (2*g[i]+g[i+1])*t
            u = [beta*x/y+10*(T+1)**1.5*t*t*c for x,y in zip(C,G)]
            assert _norm2(u) <= c+1e-13
            for i in range(T+1):
                assert B[i]-g[i]*u[i]+alpha[i]*t*sum(u[i:]) < 1e-13
            terminal = B[-1]-(1+35*t*t)*g[-1]**2/2-(c-1)**2/2
            assert terminal >= R*(1-2500*Tt*Tt)
            checks += 1

        if T <= 32:
            checks += _check_projected_budget(T, rng)

    # A posterior update may be accepted, shortened or rejected.
    seen = set()
    for mass, bit, sig, z, zp, curv, tilt in product(
            (0,2,41), (0,1), (.1,.4), (-.4,0.,.5), (-.45,0.,.501),
            (0.,.5,1.), (-20.,-.1,0.,.03,17.)):
        p = .25 if mass else 0.
        a = (1+math.sqrt(1+4*(1+bit)*mass))/2
        A = a+mass
        h = a/A
        x = (1-h)*p+h*z
        r = h*sig/2
        g = curv*x+tilt
        F = lambda w: curv*w*w/2+tilt*w
        tangent = lambda w: F(x)+g*(w-x)
        # A valid invariant constant on the entire interval, by convex
        # quadratic maximization (including the stationary point).
        candidates = [-1.,1.,p]
        if curv<1:
            candidates.append(max(-1., min(1., (p+tilt)/(1-curv))))
        B = max(F(w)-(w-p)**2/2 for w in candidates) if bit else F(p)
        if abs(g)>r and abs(z-zp)>sig/8:
            seen.add('reject')
            assert (z-zp)**2 > sig**2/64
        else:
            full = abs(g)<=r
            seen.add('full' if full else 'short')
            pp = x-max(-r,min(r,g))
            assert abs(pp)<=1-sig/2+1e-12
            Bp = tangent(pp)+.5*(pp-x)**2
            change = A*Bp-mass*B-a*tangent(zp)
            assert change <= (.5*(z-zp)**2 if full else -sig**2/16)+1e-9
        checks += 1
    assert len(seen)==3
    print(f"[PASS] Suite 13 (projected acceleration, angular gaps, posterior steps): {checks} checks")
    return checks


def test_suite_14_transition():
    checks = 0
    # Integrate in the underlying standard normal coordinate. The exact
    # mean below instead uses an antiderivative on both clipped tails.
    def phi(z):
        return math.exp(-z*z/2)/math.sqrt(2*math.pi)
    def tail(z):
        return .5*math.erfc(z/math.sqrt(2))
    def raw(w,h,z):
        b = w*(1-w)
        return w+(math.sqrt(h*b)*z if h*z*z <= b else
                  math.copysign((b+h*z*z)/2,z))
    def mean(w,h):
        b = w*(1-w)
        def overshoot(x):
            z = math.sqrt((2*x-b)/h)
            return .5*h*(z*phi(z)+(1-z*z)*tail(z))
        return w+overshoot(w)-overshoot(1-w)
    def inv(x,h):
        lo, hi = h, 1-h
        target = 2*h+(1-4*h)*x
        assert mean(lo,h) <= target <= mean(hi,h)
        for _ in range(60):
            w = (lo+hi)/2
            if mean(w,h)<target:
                lo = w
            else:
                hi = w
        return (lo+hi)/2
    def logpdf(w,h,y):
        b, r = w*(1-w), abs(y-w)
        B, E = (b,r*r/b) if r <= b else (2*r-b,2*r-b)
        return -.5*(math.log(2*math.pi*h*B)+E/h)
    dz = .002
    grid = [(i+.5)*dz for i in range(-4500,4500)]
    masses = [dz*phi(z) for z in grid]
    for h in (1/64,1/256,1/2048):
        for x in (0.,h,.1,.5,1-h,1.):
            w = inv(x,h)
            b = w*(1-w)
            X = [min(1,max(0,raw(w,h,z))) for z in grid]
            assert abs(mean(w,h)-2*h-(1-4*h)*x)<1e-14
            assert abs(_dot(X,masses)-mean(w,h))<1e-7
            for z in [-6,-1.,0.,1.,5.,math.sqrt(b/h),-math.sqrt(b/h)]:
                y = raw(w,h,z)
                jac = max(math.sqrt(h*b),h*abs(z))
                assert abs(logpdf(w,h,y)+math.log(jac)+.5*(z*z+math.log(2*math.pi)))<1e-9
            for xp in (x, .999*x+.0005, .75*x+.25, 1-x):
                v = inv(xp,h)
                Y0 = [raw(v,h,z) for z in grid]
                Y = [min(1,max(0,y)) for y in Y0]
                logs = [logpdf(v,h,y)-logpdf(w,h,y) for y in Y0]
                mx = max(logs)
                l2 = mx+math.log(sum(p*math.exp(l-mx) for p,l in zip(masses,logs)))
                cost = (xp-x)**2/(h*(h+min(x,1-x)))
                assert -3e-6 <= l2 <= 100*cost+3e-6
                # Integrate the Stein kernels from the nearer end, avoiding
                # cancellation at far tails. Differentiate Y before clipping.
                for diff in (False,True):
                    vals = [y-a if diff else y for a,y in zip(X,Y)]
                    center = _dot(vals,masses)
                    scale = abs(xp-x) if diff else 1.
                    for start, stop, step in ((0,4500,1),(8999,4499,-1)):
                        total = 0.
                        for j in range(start,stop,step):
                            z = grid[j]
                            mass = masses[j]*(vals[j]-center)
                            ker = (total+.5*mass)/phi(z)
                            total += mass
                            dy = max(h*abs(z),math.sqrt(h*v*(1-v))) if 0<Y[j]<1 else 0.
                            assert abs(ker*dy) <= 12*h*scale+1e-12
                checks += 1

    # A stopped binary filtration with a zero mean and a unit mean.
    # Vary the stopping boundary, and sum over all leaves of the tree.
    for t in (2,4,8,16):
        weights = [128*i*i/t**3 for i in range(t+1)]
        assert 40 < 1+sum(weights) <= 129
        for stop in (1,2,4,8):
            ratios = [[0.,0.] for _ in range(t+1)]
            energy = init = final = 0.
            leaves = list(product((0,1),repeat=6))
            values = [float(sum(leaf)>=3) for leaf in leaves]
            for leaf in leaves:
                means = []
                for step in range(t+1):
                    k = min(step,6,stop if leaf[0] else 6)
                    cond = [z for z,v in zip(values,leaves) if v[:k]==leaf[:k]]
                    means.append(sum(cond)/len(cond))
                init += means[0]**2
                final += means[-1]**2
                energy += sum((x-y)**2 for x,y in zip(means,means[1:]))
                j = 2
                while j <= t:
                    W = sum(weights[j//2:j])
                    V = _dot(weights[j//2:j],means[j//2:j])/W
                    p = means[j-1]
                    if V>0:
                        ratios[j][0] += p/V
                    else:
                        assert p == 0
                    if V<1:
                        ratios[j][1] += (1-p)/(1-V)
                    else:
                        assert p == 1
                    j *= 2
            assert all(max(pair)<=len(leaves)+1e-9 for pair in ratios)
            assert abs(final-init-energy)<1e-9
            checks += 1

    # Noncommuting posterior second moments, before and after a split.
    rng = random.Random(73641)
    for _ in range(120):
        I = [[1.,0.],[0.,1.]]
        u, v = [[rng.uniform(-.5,.5) for _ in range(2)] for j in range(2)]
        A = _mat_add(_outer(u,u),I,.01)
        B = _mat_add(_outer(v,v),I,.01)
        p = rng.random()
        mix = lambda a,b,t:_mat_add(_mat_scale(a,1-t),b,t)
        M = mix(A,B,p)
        J = _mat_add(mix(_sym_inv(A),_sym_inv(B),p),_sym_inv(M),-1.)
        assert _sym_mineig(J) >= -1e-11
        for theta in (.001,.2,.95,1):
            S = mix(A,M,theta)
            R = _mat_add(S,A,-(1-theta)**2)
            assert _sym_mineig(R)>=-1e-12
            H = [[1.,.2],[.2,.5]]
            assert _trace(_matmul(H,R)) <= 4*theta
            # Gaussian Laplace transform gives the second likelihood moment.
            dx = [theta*(x-y) for x,y in zip(u,v)]
            sdx = _matvec(_sym_inv(S),dx)
            var = _dot(sdx,_matvec(S,sdx))
            assert abs((2*var-_dot(sdx,dx))-_dot(sdx,dx))<1.e-10
            checks += 1
    print(f"[PASS] Suite 14 (clipped normal laws, stopped posteriors and covariance): {checks} checks")
    return checks


def test_suite_15_one_batch():
    checks = 0
    rng = random.Random(20261223)
    def disk():
        return math.sqrt(rng.random())*cmath.exp(2j*math.pi*rng.random())
    def inner(v,w):
        return (v.conjugate()*w).real
    for _ in range(320):
        x = disk()
        v,w = disk()-x,disk()-x
        if _%5 == 0:
            x = cmath.exp(2j*math.pi*rng.random())
            v,w = disk()-x,disk()-x
        if _%13 == 0:
            w = v
        if _%17 == 0:
            v = 0j
        if inner(v,w)>0:
            prev = v
            for j in range(101):
                z = cmath.sqrt((1-j/100)*v*v+j/100*w*w)
                z = min((z,-z),key=lambda u:abs(u-prev))
                assert abs(x+z)<=1+1e-11
                prev = z
            assert abs(prev-w)<1e-10
            value = (abs(w)**2-abs(v)**2+abs(w*w-v*v))/4
            a,b = [w.real,w.imag], [v.real,v.imag]
            eigs,_vectors = _jacobi_eigh(_mat_add(_outer(a,a),_outer(b,b),-1))
            assert abs(value-max(0,max(eigs))/2)<1e-10
        else:
            value = abs(w)**2/2
        objective = lambda t:abs(w-t*v)**2/(2*(1-t*t))
        _, m = _golden_min(objective,0.,1-1e-12)
        assert abs(value-min(m,objective(0)))<1e-9
        checks += 1
    for Q in (2,3,4,16,2980,2981,10000,10**15):
        for d in (1,2,9,100,100000):
            J = min(d,math.log(Q))
            alpha = math.sqrt(J/d)/64
            if Q < math.exp(8):
                assert math.erfc(.25/math.sqrt(2))*7/8 > 2/3
                assert .25/math.sqrt(.25**2+8*d) >= alpha
            else:
                assert .04*math.sqrt(J)*Q**(-.125)*(Q//2) > math.log(3)
                assert math.sqrt(J)/4/math.sqrt(J/16+2*d) >= alpha
            # Evaluate both signs, including the projection boundary.
            rho = min(alpha/6/2048,1/(80000*4**4*512))
            for G in (1/24,.2,2/3,1.,64.):
                for cos in (0.,alpha,1.):
                    direction = complex(cos,math.sqrt(1-cos*cos))
                    probes = (rho*direction,-rho*direction)
                    grad = lambda s:G+.8*s.real+.2j*s.imag
                    s = min(probes,key=lambda w:inner(grad(w),w))
                    y = s/2-1.5*grad(s)
                    y /= max(1,abs(y))
                    # Divide the one-step bound minus 1/6 by rho^2 before
                    # evaluating it, so the gain survives rounding.
                    scaled_bound = 1/6 - inner(s,y)/(3*rho*rho)
                    assert scaled_bound <= 1/2
                    if cos>=alpha:
                        assert scaled_bound <= -7/6
                        assert (inner(grad(s),s) + alpha*rho*G)/rho**2 <= 1
            checks += 1

    b,c = math.sqrt(2/3),1/math.sqrt(3)
    g = 2*b/3
    y,u,n = [b,0.],[b,c],[b,-c]
    f = lambda x:-g*x[0]+max(0,_dot(x,n))**2/2
    assert abs(f(y)-f(u)-1/6)<1e-14
    assert _norm2([_dot(u,n)*n[i]-g*(i==0)+u[i]/3 for i in range(2)])<1e-14
    assert _norm2([_dot(y,n)*n[i]-g*(i==0)+(2*c/3)*(i==1) for i in range(2)])<1e-14
    checks += 1

    def hinge(a,w,tau):
        r = abs(w)
        s = max(0.,(a-tau*r/4)/(1+.75*tau*tau))
        if tau*a>(1+tau*tau)*r:
            s = a/(1+tau*tau)
        z = math.copysign(max(0.,r-tau*s)/4,w)
        return s*a-.5*(1+tau*tau)*s*s+2*z*z, s,z
    for tau, w in product((.001,.05,.12,.249),(-2.,-.01,0.,.2,1.)):
        r = abs(w)
        for a in (-5.,0.,tau*r/4, tau*r/4+1e-6,r,2*r,(1+tau*tau)*r/tau,40*r,3.):
            value,s,z = hinge(a,w,tau)
            _, opt = _golden_min(lambda l:.5*(1+tau*tau)*l*l-a*l-max(0.,r-tau*l)**2/8,
                                 0.,max(1.,2*a+1))
            assert abs(value+opt)<1.e-9*(1+abs(opt))
            if a<=tau*r/4:
                assert s == 0. and value == r*r/8
            for da,dw in ((.1,.3),(-.02,-.3),(4.,-.001),(-10.,1.),(1.,-2.)):
                error = hinge(a+da,w+dw,tau)[0]-value-da*s-dw*z
                tol = 1.e-11*(1+abs(value))
                assert -tol<=error<=.5*da**2+.25*dw**2+tol
            checks += 1

    # Differentiate all monomials in a normal direction, so cross terms
    # between tensor slots are actually tested. Include duplicate, parallel,
    # nearly coincident, orthogonal and antipodal directions.
    rays = [[1.,0.],[2.,0.],[-1.,0.],[1.,0.],[0.,1.],[1.,1e-6],[.2,.7]]
    def weight(w,word):
        z = _norm2(w)**(2-len(word))
        for i in word:
            z *= w[i]
        return z
    K = [[0.]*len(rays) for _ in rays]
    for j in range(1,7):
        eps = 1e-6
        features = [[(weight(w+[eps],word)-weight(w+[-eps],word))/(2*eps)
                     for word in product(range(3),repeat=j)] for w in rays]
        for i,x in enumerate(rays):
            for k,y in enumerate(rays):
                prod = _norm2(x)*_norm2(y)
                cov = _dot(features[i],features[k])
                expected = j*prod*(_dot(x,y)/prod)**(j-1)
                assert abs(cov-expected)<1e-8
                K[i][k] += j**(-12)*cov
                checks += 1
        assert _sym_mineig(K)>-1e-10
    for v in ([1.,0.,0.,-1.,0.,0.,0.],[-2.,1.,0.,0.,0.,0.,0.]):
        assert abs(_dot(v,_matvec(K,v)))<1e-12
        slopes = [hinge(_dot(x,[.2,-.1]),_norm2(x),.05)[1] for x in rays]
        assert abs(_dot(v,slopes))<1e-12
        checks += 1

    # Bessel's inequality through degree 16 and coefficients 2 through 16
    # for an average of three hinges. This piecewise linear example checks
    # finite coefficients only. The smooth eleventh-derivative estimate and
    # the infinite Hermite tail in Section 17 are analytic.
    def hermites(z):
        out = [1.,z]
        for j in range(2,17):
            out.append((z*out[-1]-math.sqrt(j-1)*out[-2])/math.sqrt(j))
        return out
    coeff = [0.]*17
    second = 0.
    mesh = .002
    for j in range(-6000,6000):
        z = (j+.5)*mesh
        fz = sum(max(z-a,0.) for a in (2.,2.5,3.))/3
        prob = math.exp(-z*z/2)*mesh/math.sqrt(2*math.pi)
        second += prob*fz*fz
        for i,v in enumerate(hermites(z)):
            coeff[i] += prob*fz*v
    assert 0<_dot(coeff,coeff)<=second+1.e-9
    for i in range(2,17):
        parts = [math.exp(-a*a/2)*hermites(a)[i-2] for a in (2.,2.5,3.)]
        target = sum(parts)/(3*math.sqrt(2*math.pi*i*(i-1)))
        assert abs(coeff[i]-target)<2e-7
        checks += 1
    for _ in range(100):
        x,xp = disk(),disk()
        p1,p2 = x+xp/4,x+3*xp/4
        assert abs(1.5*p1-.5*p2-x)<1.e-12
        # Reflection cancels the perpendicular linear term.
        z,vec = disk(),disk()
        cost = lambda w:abs(w)**2/16-inner(vec,w)
        assert (cost(x+z)+cost(x-z))/2>=cost(x)-1e-14
        checks += 1
    print(f"[PASS] Suite 15 (disk interpolation, paired probes, hinge and tensor kernel): {checks} checks")
    return checks


def test_suite_16_regimes_and_geometry():
    checks = 0
    # Chebyshev interpolation in the simultaneous covering estimate.
    for M in range(1,34,2):
        nodes = [math.cos(j*math.pi/M) for j in range(M+1)]
        at_zero = math.prod(-v for v in nodes)
        weights = [-at_zero/(x*x*math.prod(x-y for y in nodes if y!=x)) for x in nodes]
        assert abs(sum(abs(w) for w in weights)-M)<1.e-9
        for k in range(M+1):
            assert abs(sum(w*x**k for w,x in zip(weights,nodes))-(k==1))<1e-10
        checks += 1
    for b, ratio, j in product((Frac(1,16), Frac(1,32), Frac(1,1024)),
                                (100,1000,100000), (1,2,3,12,27)):
        t = b*b/ratio
        r = 1-64*t/b
        q = 1/(1+4096*t/(b*b))
        assert 0 < r*q <= r*r < 1
        H = b/2
        true = H-q**j*(H+2*t+2*(1-r**j))
        lower = (4096*j*t*H/(b*b)-2*t-128*j*t/b)/(1+4096*j*t/(b*b))
        assert true >= lower > b*t/16
        checks += 1

    # Fixed norm: signed clipping, zero previous weight, opposite signs,
    # tangent lower bound, and powers in the coordinate slack estimates.
    for p in (1.001,1.01,1.1,1.2,1.25,4/3,1.5,1.99):
        k = p-1
        nu = k*k/1000
        assert 5*nu < k*k/4 and 1-7*nu>0
        assert max(-k/2+1.5*nu,3*nu-3*k/p)<-k/3
        assert (1+nu)/2 + 2.5*(-1+3*nu)+1 < -.8
        for x,y in product((-2.,-.9,-1.e-5,0.,1.e-8,.5,1.),
                           (-1.,-.5,0.,1.e-7,.2,1.,2.)):
            if not (abs(x)+abs(y)):
                continue
            info = (y-x)**2/(abs(x)+abs(y))**(2-p)
            gap = abs(y)**p-abs(x)**p-p*math.copysign(abs(x)**(p-1),x)*(y-x)
            delta = max(-abs(x),min(abs(x),y-x))
            r = y-x-delta
            assert gap+1e-13>=p*k*info/2
            assert delta*delta<=3*info*abs(x)**(2-p)+1e-13
            assert abs(r)**p<=3*info+1e-13
            checks += 1
        for exponent in (5,30,120,350):
            ts = 2**exponent
            jmax = math.floor(nu*exponent)
            times = [(ts+2**j-1)//2**j for j in range(jmax+1)]
            assert ts**(1-nu)*.999 <= times[-1] <= 2*ts**(1-nu)+1
            assert sum(times) <= 3*ts
            checks += 1

    # Thin signs and the parent quadratic on the short simplex branch.
    for b in (16.,20.,50.,100.,200.):
        for z in (0.,.1,1.,b/4,b/2,b,2*b,3*b):
            lmgf = math.log1p(math.exp(-b)*(math.cosh(z)-1))
            assert lmgf <= 2*z*z/b
            checks += 1
        for z in (0.,.25,.75,1.):
            assert math.log1p(math.exp(-b)*math.expm1(b*z/2)) <= b*z/16
            checks += 1
        for N in (2,4,9,33,100):
            U = 32*N*b
            B = 1.e6*N*U/b
            for W in (0.,1.e-8,1./N,1.,100.,1.e6):
                w = W/B
                wp = w/8+6*U/(B*B*b)
                err = math.sqrt(8*U*w/b)
                assert err <= 1/(64*N)+W/64
                assert 1/(4*N)+W-B*wp-err-math.sqrt(8*U*wp/b)>1/(64*N)
                assert .75+W-err>.5
                checks += 1
    # The remaining suffix is scheduled before observing the next reply.
    # Check conditional cancellation including acceptance indicators.
    for mass, left, right in product((1,3,7),(-2,0,1),(0,1,3)):
        probs = [Frac(mass,8),1-Frac(mass,8)]
        slopes = [left,right]
        hidden = [[0,1,1],[1,0,0]]
        for accept in product((0,1),repeat=2):
            cost = Frac()
            for p, slope, vals, take in zip(probs,slopes,hidden,accept):
                posterior = Frac(sum(vals),len(vals))
                cost += p*take*slope*sum(posterior-u for u in vals)/len(vals)
            assert cost == 0
            checks += 1
    # Harmonic prices along positive signed-mass increments.
    for t in (1,2,4,16,64,512):
        assert (1+math.log(2*t))**2 <= 4*t
        inc = [Frac(1,1+j%7) for j in range(t)]
        C = Frac(0)
        total = 0.
        for step in inc:
            C += step
            total += float(step/(C+Frac(1,100)))
        assert total<=math.log(1+100*float(C))+1e-12
        checks += 1
    # Gaussian reweighting in a non-principal basis via integration of
    # the ratio of two actual densities (rotated target covariance).
    for angle in (.01,.6,1.2):
        cs, sn = math.cos(angle),math.sin(angle)
        a = [.16,-.07]
        av = [cs*a[0]+sn*a[1],-sn*a[0]+cs*a[1]]
        sd = [.99,1.01]
        formula = sum(-math.log(p)-.5*math.log(2-p*p)+v*v/(2-p*p)
                      for v,p in zip(av,sd))
        integral = 0.
        for i,j in product(range(-80,81),repeat=2):
            x,y = i/10,j/10
            u,v = x-a[0],y-a[1]
            ll = ((cs*u+sn*v)/sd[0])**2+((-sn*u+cs*v)/sd[1])**2
            integral += math.exp(-ll+.5*(x*x+y*y))/(200*math.pi*math.prod(sd)**2)
        assert abs(math.log(integral)-formula)<1e-11
        checks += 1
    print(f"[PASS] Suite 16 (fixed norms, sparse thinning, quotient and validation): {checks} checks")
    return checks


def test_suite_17_width():
    """Exact small examples for the volume and hidden-ball arguments."""
    checks = 0

    # Integrate f_n(y) f_n(2x-y) piecewise on [0,1]. The coefficients
    # come from differentiating the inclusion-exclusion formula for the
    # volume of a cube cut by a halfspace. Check conditional normalization
    # and barycenter independently of the asserted conditional density.
    def density(n, x):
        if not 0 < x < 1:
            return Frac(0)
        return Frac(n, math.factorial(n-1))*sum(
            (-1)**j*math.comb(n, j)*(n*x-j)**(n-1)
            for j in range(n+1) if n*x > j)

    def polynomial(n, a, b, mid):
        # Power coefficients of f_n(a + b y) on the cell containing mid.
        if not 0 < a+b*mid < 1:
            return [Frac(0)]
        return [Frac(n, math.factorial(n-1))*math.comb(n-1, k)*(n*b)**k
                * sum((-1)**j*math.comb(n, j)*(n*a-j)**(n-1-k)
                      for j in range(n+1) if n*(a+b*mid) > j)
                for k in range(n)]

    for n, i in product(range(1, 6), range(1, 16)):
        x = Frac(i, 16)
        grid = {Frac(j, n) for j in range(n+1)}
        cuts = sorted(grid | {2*x-y for y in grid if 0 < 2*x-y < 1})
        moments = [Frac(0), Frac(0)]
        for lo, hi in zip(cuts, cuts[1:]):
            mid = (lo+hi)/2
            f = polynomial(n, Frac(0), 1, mid)
            g = polynomial(n, 2*x, -1, mid)
            for k, a in enumerate(f):
                for l, b in enumerate(g):
                    for t in (0, 1):
                        j = k+l+1+t
                        moments[t] += a*b*(hi**j-lo**j)/j
        assert 2*moments[0] == density(2*n, x)
        assert moments[1] == x*moments[0]
        assert density(2*n, x) <= 2*density(n, x)
        checks += 1

    # Independently minimize an upper envelope of affine pieces plus a
    # quadratic. All stationary points and pairwise intersections suffice.
    def proximal(lines, z, mu):
        candidates = {z-mu*a for a, _ in lines}
        for a, b in lines:
            for c, e in lines:
                if a != c:
                    candidates.add((e-b)/(a-c))
        def objective(y):
            return mu*max(a*y+b for a, b in lines)+(y-z)**2/2
        y = min(candidates, key=objective)
        return objective(y), z-y  # value and gradient of mu times the envelope

    # Use just two separated choices per node. Only locality is being
    # checked here, not the probability that a batch misses a random ball.
    for theta, signs in product((Frac(1, 64), Frac(1, 128)), product((-1, 1), repeat=3)):
        J = len(signs)
        mu = theta**(2*J-1)
        lines = [(Frac(0), Frac(0))]
        nodes = []
        center = Frac(0)
        for j, sign in enumerate(signs):
            radius = theta**j
            center += sign*radius/2
            for a in (-radius, radius):
                lines.append((a, -a*center-2*theta*radius**2))
            nodes.append((center, radius, list(lines)))
        assert abs(center) < 1
        assert proximal(lines, center, mu) == (0, 0)
        # Also move a probe arbitrarily far beyond the unit ball.
        for c, r, prefix in nodes:
            for sign, stretch in product((-1, 1), (5*theta, 8*theta, 1, 10**6)):
                z = c+sign*stretch*r
                reply = proximal(lines, z, mu)
                assert reply == proximal(prefix, z, mu)
                assert reply[0] >= 2*mu*theta*r**2 >= theta**(4*J)
                checks += 1

    # Compare the strict dimension and depth powers for kappa=1.
    for p in (Frac(1), Frac(21, 20), Frac(109, 100), Frac(12, 11), Frac(11, 10)):
        u = 1-1/p
        assert ((1+2*Frac(6, 5)*u)/3 < Frac(2, 5)) == (p < Frac(12, 11))
        if p < Frac(12, 11):
            beta = Frac(2) if u == 0 else (Frac(6, 5)+1/(10*u))/2
            assert beta > Frac(6, 5) and (1+2*beta*u)/3 < Frac(2, 5) < beta/2
        checks += 1
    # In the unit disk the arc [-a,a] swept from its endpoint has
    # area a - sin(2a)/2 (a sector minus a triangle). Independently
    # integrate the cone Jacobian, and check the dyadic layer weights.
    for a in (.01, .2, .7, math.pi/2, 2.0, math.pi):
        kmax = 2048
        h = 2*a/kmax
        swept = h/6*sum((1 if i in (0, kmax) else 4 if i%2 else 2)
                         *(1-math.cos(i*h)) for i in range(kmax+1))
        assert abs(swept - (a-math.sin(2*a)/2)) < 1e-11
        checks += 1
    for j in range(1, 257):
        f = Frac(j, 256)
        mass = sum(Frac(1, 2**k) for k in range(10) if f >= Frac(1, 2**(k+1)))
        assert f <= mass <= 4*f
        checks += 1

    # Directly enumerate the empirical distributions in a triangle.
    # The affine coefficients cancel in expectation even when very large.
    prob = (Frac(1, 2), Frac(1, 3), Frac(1, 6))
    start = (Frac(1), Frac(0), Frac(0))
    affine = (10**24, -10**25, 3)
    def cost(y):
        return sum(a*v + v*v/2 for a, v in zip(affine, y))
    for k, j in product(range(1, 6), (1, 2, 7)):
        h = Frac(2, j+1)
        mean = tuple((1-h)*x+h*y for x, y in zip(start, prob))
        value = Frac(0)
        visited = set()
        for seq in product(range(3), repeat=k):
            hist = tuple(seq.count(i) for i in range(3))
            visited.add(hist)
            point = tuple((1-h)*x+h*t/k for x, t in zip(start, hist))
            value += math.prod(prob[i] for i in seq)*cost(point)
        assert len(visited) == math.comb(k+2, k)
        assert value-cost(mean) == h*h*(1-_dot(prob, prob))/(2*k)
        assert value-cost(mean) <= 2*h*h/k  # diameter two in l1
        checks += 1
    # Check that the signed corners of the inner scaled cube are
    # available even at the endpoint p=infinity.
    for d, p in product((2, 3, 7, 16, 257), (2, 3, 5, 10, math.inf)):
        scale = d**(1/p-0.5)
        coord = 1/(math.sqrt(d)*scale)
        norm = coord if math.isinf(p) else (d*coord**p)**(1/p)
        assert abs(norm-1) < 1e-12
        logball = d/2*math.log(math.pi)-math.lgamma(1+d/2)
        assert d*(math.log(2)-math.log(d)/2)-logball >= d*math.log(.4)
        checks += 1
    print(f"[PASS] Suite 17 (sample means, proximal locality, powers and grids): {checks} checks")
    return checks


def main():
    total = 0
    total += test_suite_1_disjoint_blocks()
    total += test_suite_2_dense_barrier()
    total += test_suite_3_simplex_t3()
    total += test_suite_4_feasible_small_p()
    total += test_suite_5_gaussian_frames()
    total += test_suite_6_nested_high_precision()
    total += test_suite_7_fixed_width_certification()
    total += test_suite_8_phase_diagram()
    total += test_suite_9_uniform_p_to_one()
    total += test_suite_10_ordered_max_and_reused_blocks()
    total += test_suite_11_simplex_lower_bound()
    total += test_suite_12_fits_and_width()
    total += test_suite_13_euclidean_budget()
    total += test_suite_14_transition()
    total += test_suite_15_one_batch()
    total += test_suite_16_regimes_and_geometry()
    total += test_suite_17_width()
    print(f"\nALL 17 VERIFICATION SUITES PASSED ({total} checks, 0 failures).")


if __name__ == "__main__":
    main()
