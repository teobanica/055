# weingarten.py: the Weingarten sums as multiplier integrals, for O_N at p=2.
# For i in {1,2}^k and a pairing sigma, we check that
#   sum_pi delta_pi(i) W_kN(pi,sigma) = E[prod_{(r,s) in sigma} C_t(i_r,i_s)] / (m(A_1) m(A_2)),
# with C_t = ((1-t^2, it sqrt(1-t^2)), (it sqrt(1-t^2), 1-t^2)), t = u_11 over O_N,
# and m(A) = (N-1)(N+1)...(N+2A-3), A_r being half the number of indices equal to r.
import sympy as sp
from itertools import product

N, t = sp.symbols('N t')

def pairings(pts):
    if not pts:
        yield []
        return
    a = pts[0]
    for k in range(1, len(pts)):
        for p in pairings(pts[1:k]+pts[k+1:]):
            yield [(a, pts[k])]+p

def loops(p, q, k):
    mp = {}; mq = {}
    for (a, b) in p:
        mp[a] = b; mp[b] = a
    for (a, b) in q:
        mq[a] = b; mq[b] = a
    seen = set(); c = 0
    for s in range(k):
        if s in seen:
            continue
        c += 1; x = s; use = True
        while True:
            seen.add(x); x = mp[x] if use else mq[x]; use = not use
            if x == s and use:
                break
    return c

def u11_moment(m):
    # E[t^m] for t = u_11 over O_N
    if m % 2:
        return 0
    r = sp.Integer(1)
    for l in range(m//2):
        r *= sp.Rational(2*l+1)/(N+2*l)
    return r

def check(k):
    P = list(pairings(list(range(k))))
    G = sp.Matrix(len(P), len(P), lambda a, b: N**loops(P[a], P[b], k))
    W = G.inv()
    bad = 0; tot = 0
    for i in product([1, 2], repeat=k):
        if i.count(1) % 2:
            continue
        A1 = i.count(1)//2; A2 = i.count(2)//2
        m = lambda A: sp.prod([N-1+2*l for l in range(A)])
        for b, sig in enumerate(P):
            lhs = sum(W[a, b] for a, pi in enumerate(P) if all(i[x] == i[y] for (x, y) in pi))
            # conditioning side: expand the product of covariance entries in t
            ex = sp.Integer(1)
            for (x, y) in sig:
                ex *= (1-t**2) if i[x] == i[y] else sp.I*t*sp.sqrt(1-t**2)
            ex = sp.expand(ex)
            poly = sp.Poly(sp.expand(ex.subs(sp.sqrt(1-t**2), sp.Symbol('w'))), t, sp.Symbol('w'))
            val = 0
            for (et, ew), c in poly.terms():
                # w^ew with ew even, since the cross entries come in pairs
                val += c*sp.expand(sp.Poly(sp.expand(t**et*(1-t**2)**(ew//2)), t).as_expr())
            val = sp.Poly(sp.expand(val), t)
            rhs = sum(c*u11_moment(e[0]) for e, c in val.terms())/(m(A1)*m(A2))
            tot += 1
            if sp.simplify(lhs-rhs) != 0:
                bad += 1
    return tot, bad

if __name__ == '__main__':
    for k in [4, 6]:
        tot, bad = check(k)
        print('k=%d: %d pairs (i,sigma) checked, %d failures' % (k, tot, bad))
