# spwg.py: exact Weingarten integration over Sp_N, N=2m, used for checking the
# symplectic two-row formulae. Sp_N = {u in U_N : u J u^t = J}, with J having
# blocks (0 1 \\ -1 0) on the diagonal. The fixed vectors of u^{\otimes k} are the
# xi_pi(i) = prod_{(r<s) in pi} J_{i_r i_s}, with pi a pairing, and the conjugates
# are removed via ubar = J^{-1} u J. The Gram matrix is computed via loops.
from fractions import Fraction as Fr
import sys
sys.path.insert(0, '.')
from racahbeta import two_row

def pairings(pts):
    if not pts:
        yield []
        return
    a = pts[0]
    for t in range(1, len(pts)):
        rest = pts[1:t]+pts[t+1:]
        for p in pairings(rest):
            yield [(a, pts[t])]+p

def Jent(a, b):
    # J_{ab}, indices 0..N-1, pairs (0,1),(2,3),...
    if a//2 != b//2 or a == b:
        return 0
    return 1 if a % 2 == 0 else -1

def gram(P, N):
    k = 2*len(P[0])
    G = []
    for p in P:
        mp = {}
        for (r, s) in p:
            mp[r] = s; mp[s] = r
        row = []
        for q in P:
            mq = {}
            for (r, s) in q:
                mq[r] = s; mq[s] = r
            seen = set(); val = Fr(1)
            for st in range(k):
                if st in seen:
                    continue
                # traverse the cycle: pi edge, sigma edge, ...
                x = st; sign = 1; l = 0; usepi = True
                while True:
                    seen.add(x)
                    y = mp[x] if usepi else mq[x]
                    if x > y:
                        sign = -sign   # J^t = -J
                    l += 1
                    x = y; usepi = not usepi
                    if x == st and usepi:
                        break
                # product of l matrices +-J, l even: J^l = (-1)^{l/2}
                val *= sign*(-1)**(l//2)*N
            row.append(val)
        G.append(row)
    return G

def solve(G, v):
    n = len(G)
    A = [row[:]+[v[i]] for i, row in enumerate(G)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        inv = 1/A[c][c]
        A[c] = [t*inv for t in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [s-f*t for s, t in zip(A[r], A[c])]
    return [A[r][n] for r in range(n)]

def xi(p, idx):
    v = 1
    for (r, s) in p:
        v *= Jent(idx[r], idx[s])
        if v == 0:
            return 0
    return v

def conj_entry(a, b):
    # ubar_{ab} = sum (J^{-1})_{ac} u_{cd} J_{db} = sign * u_{a',b'}
    ap = a ^ 1; bp = b ^ 1
    s1 = -Jent(a, ap)   # (J^{-1})_{a,ap} = -J_{a,ap}
    s2 = Jent(bp, b)
    return s1*s2, ap, bp

class SpInt:
    def __init__(self, N, k):
        self.N = N
        self.P = list(pairings(list(range(k))))
        self.G = gram(self.P, N)
    def monomial(self, I, Jc):
        # integral of prod_r u_{I_r J_r}
        vj = [Fr(xi(p, Jc)) for p in self.P]
        if all(t == 0 for t in vj):
            return Fr(0)
        w = solve(self.G, vj)
        return sum(xi(p, I)*wp for p, wp in zip(self.P, w))
    def word(self, factors):
        # factors: list of (a,b,conj) ; expands conjugates
        I = []; Jc = []; sign = 1
        for (a, b, c) in factors:
            if c:
                s, a, b = conj_entry(a, b)
                sign *= s
            I.append(a); Jc.append(b)
        return sign*self.monomial(I, Jc)

def qmod2(k, l):
    # |q_{kl}|^2 = |u_{2k,2l}|^2 + |u_{2k,2l+1}|^2 (0-based quaternion indices)
    return [[(2*k, 2*l, 0), (2*k, 2*l, 1)], [(2*k, 2*l+1, 0), (2*k, 2*l+1, 1)]]

def product_int(S, mods):
    # integral of prod of |q|^2 factors, expanding the sums
    terms = [[]]
    for (k, l) in mods:
        terms = [t+f for t in terms for f in qmod2(k, l)]
    return sum(S.word(t) for t in terms)

if __name__ == '__main__':
    tests = {(1, 0, 1, 0): [(0, 0), (0, 1)], (1, 1, 0, 0): [(0, 0), (1, 0)],
             (1, 0, 0, 1): [(0, 0), (1, 1)], (2, 0, 0, 0): [(0, 0), (0, 0)],
             (1, 1, 1, 1): [(0, 0), (1, 0), (0, 1), (1, 1)],
             (2, 1, 1, 0): [(0, 0), (0, 0), (1, 0), (0, 1)],
             (2, 0, 0, 2): [(0, 0), (0, 0), (1, 1), (1, 1)]}
    cache = {}
    for N in [4, 6, 8, 10]:
        m = N//2
        h = Fr(2); M = h*(m-1)
        for (a, b, c, d), mods in tests.items():
            k = 2*len(mods)
            if 2*N < 2*k:
                continue
            if (N, k) not in cache:
                cache[(N, k)] = SpInt(N, k)
            S = cache[(N, k)]
            exact = product_int(S, mods)
            pred = two_row(a, b, c, d, h, M)
            print('N=%d (a,b,c,d)=%s  Weingarten %s  two-row %s  %s' % (N, (a, b, c, d), exact, pred, 'ok' if exact == pred else 'FAIL'))
