# freeproof.py: the explicit solution for O_N^+ at p=1. With S=N(1-t), P=t^2-Nt, the
# divided difference D on the conic t^2+Nty+y^2=N(t+y) satisfies D1=0, Dt=1 and
# D t^{k+1} = S D t^k - P D t^{k-1}; eta is its inverse on the polynomials vanishing at 0,
# and phi(g)=(eta g)'(0). We check, in exact arithmetic:
# (1) the Gram equations sum_sigma N^{|pi v sigma|} N^{-m} phi(F_{T(sigma)}) = 1, m<=7;
# (2) the symmetry phi(u eta(v)) = phi(v eta(u)) and the boundary identity;
# (3) the Jacobi parameters of eta in the monic phi-orthogonal basis, j<=10, against
#     a_j=(-1)^j/U_j, b_j=(-1)^j(2N/(N+2))(1/V_j+1/V_{j+1}),
#     a_{j-1}c_j=-N^2(V_{2j}-2)/((N+2)(V_{2j}+2)(V_{2j}-N)), V_j=2T_j(N/2), for N>2,
#     and the limits a_j=(-1)^j/(j+1), b_j=(-1)^j, a_{j-1}c_j=-j^2/(4j^2-1) at N=2;
# (4) the agreement with the modular tree values of free.py, for m<=8 at N=7;
# (5) numerically, at N=3,5, that phi is the normalized Askey-Wilson functional with
#     parameters (i r^(1/2), i r^(1/2), -i r^(3/2), -i r^(3/2)), base r^2, r=1/q, in the
#     variable x(z)=d+lambda(z+1/z), d=N/(N+2), lambda=-i d r^(1/2)/(1-r), |z|=1.
from fractions import Fraction as F
import mpmath as mp
from functools import lru_cache
from free import ncpairings, loops, kids, tree_table, canon_unrooted, dual_tree, P_MOD

def add(a, b, c=1):
    r = [F(0)]*max(len(a), len(b))
    for i, x in enumerate(a):
        r[i] += x
    for i, x in enumerate(b):
        r[i] += c*x
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)

def mul(a, b):
    if not a or not b:
        return ()
    r = [F(0)]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i+j] += x*y
    return tuple(r)

ONE = (F(1),); T = (F(0), F(1))

def operators(N, deg=40):
    S = (F(N), F(-N)); P = (F(0), F(-N), F(1))
    Dt = [(), ONE]
    for k in range(1, deg):
        Dt.append(add(mul(S, Dt[k]), mul(P, Dt[k-1]), -1))
    @lru_cache(None)
    def eta(g):
        out = ()
        while g:
            j = len(g); c = g[-1]/Dt[j][-1]
            out = add(out, (F(0),)*j+(c,)); g = add(g, Dt[j], -c)
        return out
    def D(f):
        r = ()
        for k, c in enumerate(f):
            r = add(r, Dt[k], c)
        return r
    phi = lambda g: eta(g)[1] if len(eta(g)) > 1 else F(0)
    return eta, phi, D

def tree_poly(eta, s):
    r = ONE
    for c in kids(s):
        r = mul(r, eta(tree_poly(eta, c)))
    return r

def rooted_string(p, k):
    # rooted string of the dual tree of p, rooted at the outer face
    adj = dual_tree(p, k)
    def canon(r, parent):
        return '('+''.join(sorted(canon(x, r) for x in adj[r] if x != parent))+')'
    return canon(0, None)

if __name__ == '__main__':
    for N in [2, 3, 5, 7]:
        eta, phi, D = operators(N)
        for m in range(1, 8):
            k = 2*m; P = ncpairings(k)
            v = [phi(tree_poly(eta, rooted_string(p, k)))/F(N)**m for p in P]
            assert all(sum(F(N)**loops(a, b, k)*y for b, y in zip(P, v)) == 1 for a in P)
        polys = [ONE, T, (F(1), F(-2), F(3)), (F(0), F(1), F(0), F(-1))]
        for u in polys:
            for w in polys:
                assert phi(mul(u, eta(w))) == phi(mul(w, eta(u)))
                g, f = u, w
                lhs = phi(add(mul(g, D(f)), mul(f, D(g)), -1))
                val = lambda h, i: h[i] if len(h) > i else F(0)
                assert lhs == val(g, 0)*val(f, 1)-val(f, 0)*val(g, 1)
        print('N=%d: Gram equations for m<=7, symmetry and boundary identity: ok' % N)
    for N in [2, 3, 4, 5, 7, 10]:
        eta, phi, D = operators(N)
        U = [1, N]; V = [2, N]
        for j in range(30):
            U.append(N*U[-1]-U[-2]); V.append(N*V[-1]-V[-2])
        p = [ONE]; nrm = [F(1)]
        for j in range(1, 12):
            f = mul(T, p[-1])
            for h, z in zip(p, nrm):
                f = add(f, h, -phi(mul(f, h))/z)
            p.append(f); nrm.append(phi(mul(f, f)))
        for j in range(11):
            a = F((-1)**j, U[j])
            b = F((-1)**j) if N == 2 else (-1)**j*F(2*N, N+2)*(F(1, V[j])+F(1, V[j+1]))
            rest = add(add(eta(p[j]), p[j+1], -a), p[j], -b)
            if j:
                beta = F(-j*j, 4*j*j-1) if N == 2 else -F(N*N*(V[2*j]-2), (N+2)*(V[2*j]+2)*(V[2*j]-N))
                rest = add(rest, p[j-1], -beta/F((-1)**(j-1), U[j-1]))
            assert rest == (), (N, j)
        print('N=%d: Jacobi parameters of eta, j<=10: ok' % N)
    mp.mp.dps = 20
    for N in [3, 5]:
        r = (N-mp.sqrt(N*N-4))/2; Q = r*r
        a = 1j*mp.sqrt(r); c = -1j*r**mp.mpf(1.5)
        d = mp.mpf(N)/(N+2); lam = -1j*d*mp.sqrt(r)/(1-r)
        def qp(u, n=120):
            p = mp.mpf(1)
            for l in range(n):
                p *= 1-u*Q**l
            return p
        def weight(th):
            z = mp.expj(th)
            return qp(z*z)*qp(1/z**2)/(qp(a*z)*qp(a/z)*qp(c*z)*qp(c/z))**2
        pts = [mp.pi*(l+0.5)/400 for l in range(400)]
        ws = [weight(th) for th in pts]
        xs = [d+2*lam*mp.cos(th) for th in pts]
        m0 = sum(ws)
        eta, phi, D = operators(N)
        err = max(abs(sum(w*x**k for w, x in zip(ws, xs))/m0-float(phi((F(0),)*k+(F(1),)))) for k in range(1, 7))
        print('N=%d: Askey-Wilson moments k<=6 agree with phi, max error %.1e' % (N, err))
    table = tree_table(7, 8)
    eta, phi, D = operators(7)
    bad = 0
    for m in range(1, 9):
        k = 2*m
        for pp in ncpairings(k):
            x = phi(tree_poly(eta, rooted_string(pp, k)))
            if (x.numerator*pow(x.denominator, -1, P_MOD)-table[canon_unrooted(dual_tree(pp, k))]) % P_MOD:
                bad += 1
    print('N=7, m<=8: agreement with the modular values of free.py, %d mismatches' % bad)
