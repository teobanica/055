# freejacobi.py: the free multiplier structure for O_N^+ at p=1, pushed to trees with
# m<=10 edges, via the dihedral symmetry. For N=4..40 and several large primes:
# (1) solve the reduced system sum_sigma N^{|pi v sigma|} w(sigma) = 1 over the dihedral
#     orbits of noncrossing pairings, and check that w depends only on the dual tree;
# (2) compute phi(t^j)=f(star_j) and the covariance eta, via the star basis t^0..t^5,
#     and the rank of the gluing form on the rooted trees with <=5 edges;
# (3) reconstruct the rationals (CRT), fit rational functions of N for phi(t^j), j<=7,
#     and for the coefficients of eta(t^j), j<=4;
# (4) compute the Jacobi parameters of eta in the monic phi-orthogonal basis, and check
#     the q-formulas for a_j, b_j and beta_j=a_{j-1}c_j, j<=4, with N=q+1/q, for N=4..24.
# Runtime: about 10 minutes.
import sys
import numpy as np
import sympy as sp
import mpmath
from fractions import Fraction as Fr
from sympy.polys.polyfuncs import rational_interpolate
from free import ncpairings, dual_tree, canon_unrooted, tree_from, glue, plant, star, rooted

PRIMES = [2147483647, 2147483629, 2147483587, 2147483579, 2147483563, 2147483549]
MAXM = 10; D = 5

def orbit_data(m):
    k = 2*m; P = ncpairings(k)
    A = np.zeros((len(P), k), dtype=np.int64)
    for r, p in enumerate(P):
        for a, b in p:
            A[r, a] = b; A[r, b] = a
    key = {tuple(A[r]): r for r in range(len(P))}
    orb = -np.ones(len(P), dtype=np.int64); reps = []; idx = np.arange(k)
    for r in range(len(P)):
        if orb[r] >= 0:
            continue
        o = len(reps); reps.append(r)
        for s in range(k):
            for refl in (False, True):
                perm = (idx+s) % k if not refl else (k-1-idx+s) % k
                b = np.empty(k, dtype=np.int64); b[perm] = perm[A[r]]
                orb[key[tuple(b)]] = o
    n = len(P); cnt = np.zeros((len(reps), len(reps), k+1), dtype=np.int64)
    for o, r in enumerate(reps):
        pi = A[r]; lab = np.tile(np.arange(k), (n, 1))
        for it in range(k):
            l1 = np.minimum(lab, lab[:, pi]); l2 = np.minimum(l1, np.take_along_axis(l1, A, axis=1))
            if np.array_equal(l2, lab):
                break
            lab = l2
        comp = (lab == np.arange(k)).sum(axis=1)
        np.add.at(cnt, (o, orb, comp), 1)
    trees = [canon_unrooted(dual_tree(P[r], k)) for r in reps]
    return trees, cnt

def solve_mod(G, b, p):
    n = len(G); A = np.concatenate([G % p, (b % p)[:, None]], axis=1).astype(np.int64)
    for c in range(n):
        piv = c+np.nonzero(A[c:, c])[0][0]
        if piv != c:
            A[[c, piv]] = A[[piv, c]]
        A[c] = (A[c]*pow(int(A[c, c]), p-2, p)) % p
        f = A[:, c].copy(); f[c] = 0
        A = (A-(f[:, None]*A[c][None, :]) % p) % p
    return A[:, n]

def small_solve(A, b, p):
    n = len(A); A = [[int(x) % p for x in row]+[int(b[i]) % p] for i, row in enumerate(A)]
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c]); A[c], A[piv] = A[piv], A[c]
        inv = pow(A[c][c], p-2, p); A[c] = [x*inv % p for x in A[c]]
        for r in range(n):
            if r != c and A[r][c]:
                g = A[r][c]; A[r] = [(x-g*y) % p for x, y in zip(A[r], A[c])]
    return [A[r][n] for r in range(n)]

def small_rank(M, p):
    A = [[x % p for x in row] for row in M]; r = 0
    for c in range(len(A[0])):
        nz = [i for i in range(r, len(A)) if A[i][c]]
        if not nz:
            continue
        A[r], A[nz[0]] = A[nz[0]], A[r]
        inv = pow(A[r][c], p-2, p); A[r] = [x*inv % p for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c]:
                g = A[i][c]; A[i] = [(x-g*y) % p for x, y in zip(A[i], A[r])]
        r += 1
    return r

def tree_values(N, p, orbits):
    table = {'()': 1}
    for m in range(1, MAXM+1):
        trees, cnt = orbits[m]; k = 2*m
        G = np.zeros((len(trees), len(trees)), dtype=np.int64)
        for c in range(k+1):
            G = (G+(cnt[:, :, c] % p)*pow(N, c, p)) % p
        w = solve_mod(G, np.ones(len(trees), dtype=np.int64), p)
        for t, x in zip(trees, w):
            v = int(x)*pow(N, m, p) % p
            assert table.get(t, v) == v, 'tree invariance fails'
            table[t] = v
    return table

def structure(N, p, orbits, rank=False):
    table = tree_values(N, p, orbits)
    f = lambda s: table[canon_unrooted(tree_from(s))]
    S = [[f(glue(star(i), star(j))) for j in range(D+1)] for i in range(D+1)]
    expand = lambda T: small_solve(S, [f(glue(T, star(j))) for j in range(D+1)], p)
    phi = [f(star(j)) for j in range(2*D+1)]
    eta = [expand(plant(star(j))) for j in range(D)]
    rk = None
    if rank:
        R = []
        for n in range(1, D+2):
            R += sorted(rooted(n))
        rk = small_rank([[f(glue(a, b)) for b in R] for a in R], p)
    return phi, eta, rk

MOD = 1
for p in PRIMES:
    MOD *= p

def crt(res):
    x = 0
    for r, p in zip(res, PRIMES):
        Mi = MOD//p; x += r*Mi*pow(Mi, -1, p)
    return x % MOD

def ratrec(a):
    r0, r1 = MOD, a; s0, s1 = 0, 1
    while 2*r1*r1 > MOD:
        q = r0//r1; r0, r1 = r1, r0-q*r1; s0, s1 = s1, s0-q*s1
    return Fr(r1, s1)

X = sp.symbols('N')

def fit(pts):
    for tot in range(0, len(pts)-5):
        for b in range(0, tot+1):
            try:
                r = rational_interpolate(pts[:tot+1], b, X=X)
            except Exception:
                continue
            if all(sp.Rational(v.numerator, v.denominator) == r.subs(X, n) for n, v in pts):
                return sp.factor(r)
    return None

if __name__ == '__main__':
    orbits = {}
    for m in range(1, MAXM+1):
        orbits[m] = orbit_data(m)
        print('m=%d: %d dihedral orbits, %d trees' % (m, len(orbits[m][0]), len(set(orbits[m][0]))), flush=True)
    Ns = list(range(4, 41)); raw = {}
    for N in Ns:
        raw[N] = [structure(N, p, orbits, rank=(i == 0)) for i, p in enumerate(PRIMES)]
    print('tree invariance for m<=%d holds for N=4..40, modulo %d primes' % (MAXM, len(PRIMES)))
    print('rank of the gluing form on the 37 rooted trees with <=5 edges:', sorted(set(raw[N][0][2] for N in Ns)))
    val = lambda N, g: ratrec(crt([g(raw[N][i]) for i in range(len(PRIMES))]))
    for j in range(8):
        print('phi(t^%d) =' % j, fit([(N, val(N, lambda d: d[0][j])) for N in Ns]))
    for j in range(D):
        for i in range(D+1):
            pts = [(N, val(N, lambda d: d[1][j][i])) for N in Ns]
            if any(v for _, v in pts):
                print('eta(t^%d), coefficient of t^%d:' % (j, i), fit(pts))
    # Jacobi parameters of eta in the monic phi-orthogonal basis, checked against the q-formulas
    mpmath.mp.dps = 50
    bq = lambda j, q: (-1)**j*2*q**j*(q**(2*j+1)+1)*(q**2+1)/((q+1)*(q**(2*j)+1)*(q**(2*j+2)+1))
    betaq = lambda j, q: -q**(2*j-1)*(q-1)**2*(q**(2*j)-1)**2*(q**2+1)**2/((q**(2*j-1)-1)*(q**(2*j+1)-1)*(q**2-1)**2*(q**(2*j)+1)**2)
    aq = lambda j, q: (-1)**j*(q-1/q)/(q**(j+1)-q**(-j-1))
    worst = 0
    for N in range(4, 25):   # for N>=25 the 6 primes are not enough for phi(t^9), phi(t^10)
        phi = [val(N, lambda d: d[0][j]) for j in range(2*D+1)]
        eta = [[val(N, lambda d: d[1][j][c]) for c in range(D+1)] for j in range(D)]
        ip = lambda a, b: sum(a[i]*b[j]*phi[i+j] for i in range(len(a)) for j in range(len(b)))
        P = []
        for j in range(D+1):
            v = [Fr(0)]*j+[Fr(1)]
            for qq in P:
                c = ip(v, qq)/ip(qq, qq)
                v = [(v[i] if i < len(v) else 0)-c*(qq[i] if i < len(qq) else 0) for i in range(max(len(v), len(qq)))]
            P.append(v)
        def eta_apply(a):
            r = [Fr(0)]*(D+1)
            for j, c in enumerate(a):
                for i in range(D+1):
                    r[i] += c*eta[j][i]
            return r
        coef = [[ip(eta_apply(P[j]), P[k])/ip(P[k], P[k]) for k in range(D+1)] for j in range(D)]
        assert all(coef[j][k] == 0 for j in range(D) for k in range(D+1) if k < j-1), 'not tridiagonal'
        q = (mpmath.mpf(N)+mpmath.sqrt(mpmath.mpf(N)**2-4))/2
        for j in range(D):
            worst = max(worst, abs(mpmath.mpf(coef[j][j].numerator)/coef[j][j].denominator-bq(j, q)))
            if j+1 <= D:
                worst = max(worst, abs(mpmath.mpf(coef[j][j+1].numerator)/coef[j][j+1].denominator-aq(j, q)))
            if j >= 1:
                beta = coef[j-1][j]*coef[j][j-1]
                worst = max(worst, abs(mpmath.mpf(beta.numerator)/beta.denominator-betaq(j, q)))
    print('eta tridiagonal in the phi-orthogonal basis; q-formulas for a_j, b_j, beta_j, j<=4, N=4..24: max error %s' % mpmath.nstr(worst, 3))
