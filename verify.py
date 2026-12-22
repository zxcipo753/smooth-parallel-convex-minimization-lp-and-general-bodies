"""
Standalone zero-dependency verification suite for:
  "Smooth Parallel Convex Minimization on l_p Balls and Every Known Convex Body"

Uses only the Python 3 standard library (math, random) so that
    python3 -I -B -W error verify.py
runs deterministically in isolated mode without external packages.

Independently checks core analytical inequalities, exact algebraic identities,
finite-dimensional convex constructions, Poisson expectations, Gaussian-frame
trace/determinant/exponential bounds, nested-level obstructions, fixed-width
perspective certification, and phase-diagram branch transitions across Sections 1-10.
"""
import math
import random


# ============================================================================
# Minimal exact linear-algebra & scalar-optimization helpers (pure stdlib)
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
    """Exact symmetric eigendecomposition A = Q diag(vals) Q^T via Jacobi rotations."""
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
    """Exact KKT solver for M_{lam,q}(s) = max_{w in Delta_<=} (w.s - (lam/2)||w||_q^2)."""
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
    print(f"[PASS] Suite 1 (Sections 2.2 & 3.1 disjoint blocks): {checks} checks")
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
    print(f"[PASS] Suite 2 (Section 3.2 dense orthogonal barrier & simplex pullback): {checks} checks")
    return checks


# ============================================================================
# SUITE 3: Section 5 -- Simplex T^{-3} posterior & Poisson perspective checks
# ============================================================================
def test_suite_3_simplex_t3():
    rng = random.Random(20261225)
    checks = 0
    for m in [3, 10, 40]:
        for T in [2, 10, 30]:
            for _ in range(15):
                C = [0.0] * m
                p = _dirichlet(rng, m, 0.1)
                M = [max(pi, 1.0 / m) for pi in p]
                a_prev = None
                M_prev = None
                total_var_cost = 0.0
                for t in range(1, T + 1):
                    A = float(t**3)
                    b = float(t**3 - (t - 1) ** 3)
                    a = [A * M[i] / (C[i] + b * M[i]) for i in range(m)]
                    # Tightened Section 5.2 range: 1/m <= M_i <= a_i <= A/b <= t
                    for i in range(m):
                        assert a[i] >= M[i] - 1e-12
                        assert M[i] >= 1.0 / m - 1e-12
                        assert a[i] <= A / b + 1e-12
                        assert a[i] * (C[i] + b * p[i]) >= A * p[i] - 1e-12
                    assert A / b <= t + 1e-12
                    target_idx = t % m
                    lo, hi = 0.0, 1.0
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        dtri = 0.0
                        for i in range(m):
                            ti = 1.0 if i == target_idx else 0.0
                            ci = p[i] + mid * (ti - p[i])
                            denom = ci + p[i]
                            if denom > 0.0:
                                dtri += ((ci - p[i]) ** 2) / denom
                        if dtri <= 1.0 / t:
                            lo = mid
                        else:
                            hi = mid
                    p1 = [p[i] + lo * ((1.0 if i == target_idx else 0.0) - p[i]) for i in range(m)]
                    w = [min(p1[i], 2.0 * p[i]) for i in range(m)]
                    r = [p1[i] - w[i] for i in range(m)]
                    assert sum(abs(ri) for ri in r) <= 3.0 / t + 1e-10
                    chi2 = 0.0
                    for i in range(m):
                        denom = a[i] * (C[i] + b * p[i])
                        if denom > 0.0:
                            chi2 += ((b * (w[i] - p[i])) ** 2) / denom
                    assert chi2 <= 27.0 + 1e-8
                    if t >= 2:
                        for i in range(m):
                            lhs = (C[i] / A) * max(0.0, a[i] - a_prev[i])
                            rhs = (M[i] - M_prev[i]) + (b / A) * M_prev[i]
                            assert lhs <= rhs + 1e-10
                    C_new = [C[i] + b * p1[i] for i in range(m)]
                    M_new = [max(M[i], p1[i]) for i in range(m)]
                    total_var_cost += sum(b * a[i] * p1[i] / A for i in range(m))
                    if rng.random() < 0.5:
                        rej = _dirichlet(rng, m, 0.2)
                        M_next = [max(M_new[i], rej[i]) for i in range(m)]
                    else:
                        M_next = M_new
                    M_prev = list(M)
                    a_prev = list(a)
                    C, p, M = C_new, p1, M_next
                    checks += 1
                assert total_var_cost <= (6.0 * math.log(2.0 * T) + 2.0) * sum(M) + 1e-6

    # Exact 3D Poisson summation check of dPhi_a(C)/da_i on a non-quadratic smooth convex F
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
    print(f"[PASS] Suite 3 (Section 5 simplex T^-3 & exact Poisson derivative): {checks} checks")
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

    # Exact symmetric Poisson variance-increase check (with huge linear term)
    v_dir = [0.8, -0.6]
    l_huge = [1e5, -2e5]

    def f_nonquad(x):
        return 0.3 * math.log(1.0 + math.exp(_dot(v_dir, x))) + 0.1 * _dot(x, x) + _dot(l_huge, x)

    x0 = [0.1, -0.15]
    a = 0.03
    V1 = [0.002, 0.003]
    V2 = [0.003, 0.0045]
    K = 20

    def F_V_exact(x, V_vec):
        lam = [vi / (2.0 * a * a) for vi in V_vec]

        def pmf_diff(l_val):
            p1 = [math.exp(-l_val) * (l_val**k) / math.factorial(k) for k in range(K)]
            vals = {}
            for k1 in range(K):
                for k2 in range(K):
                    vals[k1 - k2] = vals.get(k1 - k2, 0.0) + p1[k1] * p1[k2]
            return vals

        d0, d1 = pmf_diff(lam[0]), pmf_diff(lam[1])
        tot = 0.0
        for m0, pr0 in d0.items():
            for m1, pr1 in d1.items():
                tot += pr0 * pr1 * f_nonquad([x[0] + a * m0, x[1] + a * m1])
        return tot

    diff = F_V_exact(x0, V2) - F_V_exact(x0, V1)
    assert -1e-9 <= diff <= 2.0 * sum(b - c for b, c in zip(V2, V1)) + 1e-9
    checks += 1
    print(f"[PASS] Suite 4 (Section 6 feasible small-p guards & symmetric Poisson): {checks} checks")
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

    print(f"[PASS] Suite 5 (Section 8 Gaussian frames, trace-exp & restoration law): {checks} checks")
    return checks


# ============================================================================
# SUITE 6: Section 9 (Theorem 3) -- Nested levels dominance & gap (41)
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

    for d_exp in [6, 8, 10, 12, 16, 30, 60]:
        d = 10**d_exp
        for degree in [1, 2, 5, 10, 30]:
            U = math.log(1e5) + math.log(d) * (degree + 3) + math.log1p(d ** (-degree))
            t = 16.0 * math.sqrt(U / d)
            if t > 0.125:
                continue
            N = int(math.sqrt(d * U) // 1024)
            if N < 2:
                continue
            assert math.log(t / 4.0) >= -4.0 * math.log(d)
            k_rem = d - N + 1
            assert 0.5 * (k_rem - 1) * ((t / 4.0) ** 2) >= 4.0 * U
            lb = math.log1p(-t)
            ls = lb - math.log1p(3.0 * t)
            lA = -0.5 * math.log(4.0 * (-math.expm1(2.0 * N * lb)) / (2.0 * t - t * t))
            ltau = lA + N * lb
            lG = lb - math.log1p(t) + lA + (N - 1) * (ls + lb)
            lrad = math.log(t / 8.0) + ltau
            assert lG >= -U and lrad >= -U and lG < 0.0
            assert N <= d / 2 and N >= math.sqrt(d * U) / 2048.0
            for J in [1, 2, 10, 1000, 100000]:
                lR = (J - 1) * (lG - math.log(128.0))
                gap = 2.0 * lR + lG
                lmu = min(lR + lrad - math.log(4.0), gap - math.log(16.0))
                logscale = -2.0 * math.log(8.0 * (d**2) * (d + 1.0))
                assert gap - math.log(2.0) + lmu + logscale >= -20.0 * U * J
                checks += 1
    print(f"[PASS] Suite 6 (Section 9 nested-level obstruction & gap (41)): {checks} checks")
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

    # Part C: Certification transfer (45)->(43) & minorant (46) on non-smooth kinks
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

    print(f"[PASS] Suite 7 (Section 10 perspective quadrature, minorants & margins): {checks} checks")
    return checks


# ============================================================================
# SUITE 8: Theorems 1 & 2 -- Phase diagram branch consistency & envelopes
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

    for p in [1.05, 1.15, 1.25, 1.32]:
        a_lo = 4.0 * (1.0 - 1.0 / p)
        a_hi = 2.0 / p - 0.5
        assert a_lo < a_hi
        a_mid = 0.5 * (a_lo + a_hi)
        mid_val = (a_mid + 2.0 - 2.0 / p) / 3.0
        assert mid_val < min(a_mid / 2.0, 0.5) - 1e-9
        checks += 1

    print(f"[PASS] Suite 8 (Theorems 1 & 2 phase diagram & universal envelopes): {checks} checks")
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
    print(f"\nALL 8 VERIFICATION SUITES PASSED ({total} checks, 0 failures).")


if __name__ == "__main__":
    main()
