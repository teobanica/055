# bistochastic.py: one row of B_N = {u in O_N : u xi = xi}, xi the all-one vector.
# (1) the conditioning formula, with the multiplier eta integrated out, gives
#     I(a) = sum_b prod binom(a_j,b_j) N^{-(A-B)} r^B Wick_P(b) / m_{N-1}(B/2),
#     with P = 1 - J/N and r^2 = (N-1)/N; checked against Monte Carlo;
# (2) the maximum of prod u_j^2 on the first row, via the 2-value Lagrange
#     solution, checked against numerical optimization;
# (3) the Laplace asymptotics, checked against quadrature at N = 3,4.
import numpy as np
from fractions import Fraction as Fr
from itertools import product
from math import comb, lgamma, log, exp, pi, sqrt
from scipy.optimize import minimize

def pairings(pts):
    if not pts:
        yield []
        return
    a = pts[0]
    for t in range(1, len(pts)):
        for p in pairings(pts[1:t]+pts[t+1:]):
            yield [(a, pts[t])]+p

def wickP(b, N):
    pts = [j for j, bj in enumerate(b) for _ in range(bj)]
    if len(pts) % 2:
        return Fr(0)
    tot = Fr(0)
    for p in pairings(list(range(len(pts)))):
        v = Fr(1)
        for (x, y) in p:
            v *= Fr(N-1, N) if pts[x] == pts[y] else Fr(-1, N)
        tot += v
    return tot

def mchi(M, j):
    r = Fr(1)
    for i in range(j):
        r *= M+2*i
    return r

def exact_row(a, N):
    tot = Fr(0)
    for b in product(*[range(aj+1) for aj in a]):
        B = sum(b)
        if B % 2:
            continue
        c = Fr(1)
        for aj, bj in zip(a, b):
            c *= comb(aj, bj)
        tot += c*Fr(1, N)**(sum(a)-B)*Fr(N-1, N)**(B//2)*wickP(b, N)/mchi(N-1, B//2)
    return tot

def mc_row(a, N, n=2*10**6, seed=1):
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, N))
    g -= g.mean(axis=1, keepdims=True)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    u = 1/N+sqrt((N-1)/N)*g
    return np.mean(np.prod(u**np.array(a), axis=1))

def lagrange_max(N):
    # b negative entries -beta, a=N-b positive entries alpha
    best = None
    for b in range(1, N-1):
        a = N-b
        be = (sqrt((N-1)*a/b)-1)/N
        al = (1+sqrt((N-1)*b/a))/N
        F = 2*a*log(al)+2*b*log(be)
        if best is None or F > best[0]+1e-12:
            best = (F, b, al, be)
    return best

def numeric_max(N, tries=200, seed=0):
    rng = np.random.default_rng(seed)
    best = -1e9
    cons = [{'type': 'eq', 'fun': lambda u: u.sum()-1}, {'type': 'eq', 'fun': lambda u: (u*u).sum()-1}]
    for _ in range(tries):
        u0 = rng.standard_normal(N); u0 -= u0.mean(); u0 /= np.linalg.norm(u0); u0 = 1/N+sqrt((N-1)/N)*u0
        res = minimize(lambda u: -np.sum(np.log(u*u+1e-300)), u0, constraints=cons, method='SLSQP', options={'maxiter': 500, 'ftol': 1e-14})
        if res.success:
            best = max(best, -res.fun)
    return best

def laplace(N, k):
    # sum over the maximum points of e^{kF} (2pi/k)^{(N-2)/2} det(-H)^{-1/2} / vol
    F, b, al, be = lagrange_max(N)
    a = N-b
    ev_a = 2*(al+be)/(al*al*be)
    ev_b = 2*(al+be)/(al*be*be)
    logdet = (a-1)*log(ev_a)+(b-1)*log(ev_b)
    npts = comb(N, b)
    d = N-2
    logvol = log(2)+(d+1)/2*log(pi)-lgamma((d+1)/2)+d/2*log((N-1)/N)
    # returned divided by the exponential factor M_N^k = e^{kF}
    return npts*exp(d/2*log(2*pi/k)-logdet/2-logvol)

def scaled(u, k, F):
    with np.errstate(divide='ignore'):
        return np.exp(k*(np.sum(np.log(u*u), axis=1)-F))

def quad_row(N, k, n=4000):
    # one row of B_N: circle (N=3) or 2-sphere (N=4) of radius r around xi/N,
    # integral of e^{kF} divided by M_N^k = e^{kF_max}
    r = sqrt((N-1)/N)
    F = lagrange_max(N)[0]
    if N == 3:
        e1 = np.array([1, -1, 0])/sqrt(2); e2 = np.array([1, 1, -2])/sqrt(6)
        t = np.linspace(0, 2*pi, n, endpoint=False)
        u = 1/3+r*(np.outer(np.cos(t), e1)+np.outer(np.sin(t), e2))
        return np.mean(scaled(u, k, F))
    if N == 4:
        e1 = np.array([1, -1, 0, 0])/sqrt(2); e2 = np.array([1, 1, -2, 0])/sqrt(6); e3 = np.array([1, 1, 1, -3])/sqrt(12)
        x, w = np.polynomial.legendre.leggauss(n//4)
        ph = np.linspace(0, 2*pi, n//2, endpoint=False)
        tot = 0.0
        for xi, wi in zip(x, w):
            s = sqrt(1-xi*xi)
            u = 1/4+r*(np.outer(s*np.cos(ph), e1)+np.outer(s*np.sin(ph), e2)+xi*e3)
            tot += wi*np.mean(scaled(u, k, F))
        return tot/2

if __name__ == '__main__':
    print('(1) one-row formula vs Monte Carlo')
    for N, a in [(4, (4, 0, 0, 0)), (4, (2, 2, 0, 0)), (5, (3, 1, 0, 0, 0)), (5, (2, 2, 2, 0, 0)), (6, (1, 1, 1, 1, 0, 0))]:
        print('  N=%d a=%s exact=%s=%.6f  MC=%.6f' % (N, a, exact_row(a, N), float(exact_row(a, N)), mc_row(a, N)))
    print('(2) maxima of prod u_j^2 on a row of B_N, normalized by N^N')
    for N in range(3, 17):
        F, b, al, be = lagrange_max(N)
        nm = numeric_max(N, tries=60)
        print('  N=%2d b=%2d alpha=%.6f beta=%.6f N^N max=%.8f numeric=%.8f %s' % (N, b, al, be, exp(F+N*log(N)), exp(nm+N*log(N)), 'square' if int(round(sqrt(N)))**2 == N else ''))
    print('(3) Laplace constants C_N, and checks against quadrature')
    for N in range(3, 11):
        print('  N=%2d  C_N=%.10f' % (N, laplace(N, 1)))
    print('  C_3 vs 1/sqrt(2pi): %.12f %.12f' % (laplace(3, 1), 1/sqrt(2*pi)))
    for N in [3, 4]:
        for k in [50, 100, 200, 400, 800]:
            q = quad_row(N, k)
            print('  N=%d k=%3d  quadrature/Laplace = %.6f' % (N, k, q/laplace(N, k)))
