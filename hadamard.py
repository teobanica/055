# hadamard.py: Hadamard points of B_N, C_N, Sp_N, and two-row maxima for B_N.
# (1) Sp_N, N=2m: the matrix F_m(1+j)/sqrt(2m), written in complex form, is in Sp_N
#     and has all entries of modulus 1/sqrt(N);
# (2) B_N with N=4m^2: 3 orthonormal rows with sums 1 and entries +-1/sqrt(N),
#     constructed from the column counts;
# (3) numerical maxima of prod u_ij^2 over the first 2 rows of B_N;
# (4) the maximum point for 2 rows of B_6, and its image in the first 3 rows of O_6;
# (5) for N=6,14,18,34,38, the points of B_N coming from the 3-row maxima of O_N.
import numpy as np
from math import sqrt, log, exp
from scipy.optimize import minimize

def quat_complex(z, w):
    return np.array([[z, w], [-np.conj(w), np.conj(z)]])

def sp_fourier(m):
    N = 2*m
    om = np.exp(2j*np.pi/m)
    U = np.zeros((N, N), complex)
    for a in range(m):
        for b in range(m):
            c = om**(a*b)/sqrt(2*m)
            U[2*a:2*a+2, 2*b:2*b+2] = quat_complex(c, c)
    return U

def Jmat(N):
    J = np.zeros((N, N))
    for l in range(N//2):
        J[2*l, 2*l+1] = 1; J[2*l+1, 2*l] = -1
    return J

def bn_hadamard3(n):
    # N=n^2, n even: counts of the column types (s1,s2,s3), T = sum of x1x2x3
    N = n*n
    for T in range(-N, N+1):
        c = {}
        ok = True
        for s in [(a, b, d) for a in (1, -1) for b in (1, -1) for d in (1, -1)]:
            num = N+n*sum(s)+T*s[0]*s[1]*s[2]
            if num % 8 or num < 0:
                ok = False; break
            c[s] = num//8
        if ok:
            cols = [s for s, k in c.items() for _ in range(k)]
            return np.array(cols).T/n
    return None

def bn_max2(N, tries=300, seed=0):
    rng = np.random.default_rng(seed)
    xi = np.ones(N)
    def f(v):
        u = v.reshape(2, N); return -np.sum(np.log(u*u+1e-300))
    cons = [{'type': 'eq', 'fun': lambda v: v.reshape(2, N)@xi-1},
            {'type': 'eq', 'fun': lambda v: (lambda u: [u[0]@u[0]-1, u[1]@u[1]-1, u[0]@u[1]])(v.reshape(2, N))}]
    best = -1e9
    for _ in range(tries):
        g = rng.standard_normal((N-1, N-1)); q, _ = np.linalg.qr(g)
        # random element of B_N: conjugate O_{N-1} on the complement of xi
        e = np.linalg.qr(np.column_stack([xi, rng.standard_normal((N, N-1))]))[0]
        e[:, 0] = xi/sqrt(N)
        O = np.zeros((N, N)); O[0, 0] = 1; O[1:, 1:] = q
        u0 = (e@O@e.T)[:2]
        res = minimize(f, u0.ravel(), constraints=cons, method='SLSQP', options={'maxiter': 1000, 'ftol': 1e-14})
        if res.success:
            best = max(best, -res.fun)
    return best

def b6_point():
    # the maximum point for 2 rows of B_6, and its image in the first 3 rows of O_6
    a, b = 1/(2*sqrt(2)), 0.5
    U = np.array([[-a, -a, a, a, b, b], [a, a, -a, -a, b, b]])
    eps = np.array([1, 1, 1, 1, 1, -1])
    V = np.vstack([np.ones(6)/sqrt(6), U*eps])
    val = np.prod(U**2)*6**12
    print('B_6 point: sums %s, Gram error %.1e, 6^12 prod u^2 = %.12f, (729/1024)^2 = %.12f' % (
        U.sum(axis=1), np.abs(U@U.T-np.eye(2)).max(), val, (729/1024)**2))
    print('image in O_6: Gram error %.1e, 6^18 prod v^2 = %.12f' % (np.abs(V@V.T-np.eye(3)).max(), np.prod(V**2)*6**18))


def special_point(N):
    # N=2M, M odd, q in {M-1,M+1} with q=2m^2: 2 rows of B_N obtained from the
    # 3-row maximum points of O_N by changing signs, then polished by SLSQP
    M = N//2; m = None
    for q in (M-1, M+1):
        r = int(round(sqrt(q/2)))
        if 2*r*r == q:
            m = r; break
    cA = 1/sqrt(2*q); cB = 1/sqrt(2*(N-q))
    A = [cA]*(q//2+m)+[-cA]*(q//2-m)
    B = [cB]*((N-q)//2)+[-cB]*((N-q)//2)
    U = np.array([A+B, A+[-v for v in B]])
    val = exp(np.sum(np.log(U**2))+2*N*log(N))
    ref = (M**(2*M)/((M-1)**(M-1)*(M+1)**(M+1)))**2
    xi = np.ones(N)
    f = lambda v: -np.sum(np.log(v.reshape(2, N)**2))
    cons = [{'type': 'eq', 'fun': lambda v: v.reshape(2, N)@xi-1},
            {'type': 'eq', 'fun': lambda v: (lambda u: [u[0]@u[0]-1, u[1]@u[1]-1, u[0]@u[1]])(v.reshape(2, N))}]
    rng = np.random.default_rng(0)
    best = val
    for _ in range(20):
        res = minimize(f, (U+1e-3*rng.standard_normal(U.shape)).ravel(), constraints=cons, method='SLSQP', options={'maxiter': 2000, 'ftol': 1e-15})
        if res.success:
            best = max(best, exp(-res.fun+2*N*log(N)))
    print('N=%2d q=%2d: sums %s, Gram error %.1e, N^{2N} value %.12f, O_N 3-row value %.12f, after local search %.12f' % (
        N, q, np.round(U.sum(axis=1), 12), np.abs(U@U.T-np.eye(2)).max(), val, ref, best))

if __name__ == '__main__':
    b6_point()
    for N in [6, 14, 18, 34, 38]:
        special_point(N)
    for m in [1, 2, 3, 5]:
        U = sp_fourier(m); N = 2*m; J = Jmat(N)
        print('Sp_%d: unitary %.1e, uJu^t=J %.1e, entries |.|^2 N in [%.6f,%.6f]' % (
            N, np.abs(U@U.conj().T-np.eye(N)).max(), np.abs(U@J@U.T-J).max(), (np.abs(U)**2*N).min(), (np.abs(U)**2*N).max()))
    for n in [2, 4, 6, 8]:
        H = bn_hadamard3(n)
        print('B_%d: 3 rows, sums %s, Gram error %.1e' % (n*n, np.round(H.sum(axis=1), 12), np.abs(H@H.T-np.eye(3)).max()))
    print('two-row maxima of B_N, normalized by N^{2N}:')
    for N in range(3, 13):
        print('  N=%2d  %.6f' % (N, exp(bn_max2(N)+2*N*log(N))))

