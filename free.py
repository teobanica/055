# free.py: the row-summed Weingarten function of O_N^+, at p=1.
# For sigma a noncrossing pairing of 2m points, w(sigma) = sum_pi W_{2m,N}(pi,sigma),
# which is the coefficient of xi_sigma in the projection of e_1^{\otimes 2m} onto the
# fixed vectors. We check, modulo a large prime, for all the pairings with m<=8 blocks:
# (1) w(sigma) depends only on the dual tree T(sigma), whose vertices are the faces of
#     sigma and whose edges are its blocks;
# (2) the free multiplier structure: with f(T) = N^m w, the rooted trees are, modulo
#     the gluing form, polynomials in the single edge t, of degree at most the number
#     of edges, the planting map T -> (T) being compatible with this, and phi-symmetric;
# and we print the symbolic values for m<=4, and the first values of phi and eta.
import sys
import sympy as sp
from fractions import Fraction as Fr
from sympy.polys.matrices import DomainMatrix

P_MOD = 2147483629

def ncpairings(k):
    def gen(pts):
        if not pts:
            yield []
            return
        a = pts[0]
        for t in range(1, len(pts), 2):
            for x in gen(pts[1:t]):
                for y in gen(pts[t+1:]):
                    yield [(a, pts[t])]+x+y
    return list(gen(list(range(k))))

def loops(p, q, k):
    mp = {}; mq = {}
    for a, b in p:
        mp[a] = b; mp[b] = a
    for a, b in q:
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

# ---- trees: adjacency dicts, canonical forms
def dual_tree(p, k):
    sig = {}
    for a, b in p:
        sig[a] = b; sig[b] = a
    perm = {x: sig[(x+1) % k] for x in range(k)}
    face = {}; nf = 0
    for x in range(k):
        if x in face:
            continue
        y = x
        while y not in face:
            face[y] = nf; y = perm[y]
        nf += 1
    adj = {v: [] for v in range(nf)}
    for a, b in p:
        adj[face[a]].append(face[b]); adj[face[b]].append(face[a])
    return adj

def canon(adj, r, parent):
    return '('+''.join(sorted(canon(adj, x, r) for x in adj[r] if x != parent))+')'

def centers(adj):
    deg = {v: len(adj[v]) for v in adj}
    layer = [v for v in adj if deg[v] <= 1]; left = len(adj)
    while left > 2:
        left -= len(layer); new = []
        for v in layer:
            for u in adj[v]:
                deg[u] -= 1
                if deg[u] == 1:
                    new.append(u)
        layer = new
    return layer

def canon_unrooted(adj):
    c = centers(adj)
    if len(c) == 1:
        return canon(adj, c[0], None)
    a, b = c
    return '['+''.join(sorted([canon(adj, a, b), canon(adj, b, a)]))+']'

def tree_from(s):
    adj = {}; stack = []; cnt = 0
    for ch in s:
        if ch == '(':
            adj[cnt] = []
            if stack:
                adj[stack[-1]].append(cnt); adj[cnt].append(stack[-1])
            stack.append(cnt); cnt += 1
        else:
            stack.pop()
    return adj

def kids(s):
    inner = s[1:-1]; out = []; depth = 0; start = 0
    for i, ch in enumerate(inner):
        depth += 1 if ch == '(' else -1
        if depth == 0:
            out.append(inner[start:i+1]); start = i+1
    return out

def glue(a, b):
    return '('+''.join(sorted(kids(a)+kids(b)))+')'

def plant(s):
    return '('+s+')'

def star(j):
    return '('+'()'*j+')'

def rooted(n, memo={}):
    if n in memo:
        return memo[n]
    if n == 1:
        memo[1] = {'()'}
        return memo[1]
    out = set()
    def forests(m, minc):
        if m == 0:
            yield []
            return
        for s in range(1, m+1):
            for t in sorted(rooted(s)):
                if minc is None or (s, t) >= minc:
                    for rest in forests(m-s, (s, t)):
                        yield [t]+rest
    for fo in forests(n-1, None):
        out.add('('+''.join(sorted(fo))+')')
    memo[n] = out
    return out

# ---- linear algebra modulo P_MOD
def solve_mod(G, b):
    n = len(G); p = P_MOD
    A = [[x % p for x in row]+[b[i] % p] for i, row in enumerate(G)]
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c]); A[c], A[piv] = A[piv], A[c]
        inv = pow(A[c][c], p-2, p); A[c] = [x*inv % p for x in A[c]]
        for r in range(n):
            if r != c and A[r][c]:
                g = A[r][c]; Ar = A[r]; Ac = A[c]
                A[r] = [(x-g*y) % p for x, y in zip(Ar, Ac)]
    return [A[r][n] for r in range(n)]

def rank_mod(M):
    p = P_MOD; A = [[x % p for x in row] for row in M]; r = 0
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

def tree_table(N, maxm):
    p = P_MOD; table = {'()': 1}
    for m in range(1, maxm+1):
        k = 2*m; P = ncpairings(k)
        G = [[pow(N, loops(a, b, k), p) for b in P] for a in P]
        w = solve_mod(G, [1]*len(P))
        vals = {}
        for pp, x in zip(P, w):
            vals.setdefault(canon_unrooted(dual_tree(pp, k)), set()).add(x*pow(N, m, p) % p)
        assert all(len(v) == 1 for v in vals.values()), 'tree invariance fails'
        for key, v in vals.items():
            table[key] = v.pop()
        print('  N=%d, m=%d: %d pairings, %d trees, one value per tree' % (N, m, len(P), len(vals)), flush=True)
    return table

def structure(N, table):
    p = P_MOD
    f = lambda s: table[canon_unrooted(tree_from(s))]
    R3 = []
    for n in range(1, 5):
        R3 += sorted(rooted(n))
    R4 = R3+sorted(rooted(5))
    edges = lambda s: s.count('(')-1
    M = [[f(glue(a, b)) for b in R4] for a in R4]
    S = [[f(glue(star(i), star(j))) for j in range(5)] for i in range(5)]
    expand = lambda T: solve_mod(S, [f(glue(T, star(j))) for j in range(5)])
    coef = {T: expand(T) for T in R4}
    ok1 = all((f(glue(T, U))-sum(coef[T][j]*f(glue(star(j), U)) for j in range(5))) % p == 0 for T in R4 for U in R4)
    ok2 = all((f(glue(plant(T), U))-sum(coef[T][j]*f(glue(plant(star(j)), U)) for j in range(4))) % p == 0 for T in R3 for U in R3)
    deg = all(all(coef[T][j] == 0 for j in range(edges(T)+1, 5)) for T in R4)
    phi = [f(star(j)) for j in range(5)]
    eta = [expand(plant(star(j))) for j in range(4)]
    phimul = lambda i, c: sum(c[l]*phi[i+l] for l in range(5) if c[l] and i+l <= 4) % p
    sym = all((phimul(i, eta[j])-phimul(j, eta[i])) % p == 0 for i in range(4) for j in range(4) if i+j+1 <= 4)
    print('  N=%d: gluing rank %d on %d rooted trees with <=4 edges, star expansion %s, planting %s, degree bound %s, phi-symmetry %s' % (
        N, rank_mod(M), len(R4), ok1, ok2, deg, sym))

def symbolic(maxm=4):
    N = sp.symbols('N'); K = sp.QQ.frac_field(N)
    for m in range(1, maxm+1):
        k = 2*m; P = ncpairings(k)
        G = DomainMatrix([[K.from_sympy(N**loops(a, b, k)) for b in P] for a in P], (len(P), len(P)), K)
        w = G.lu_solve(DomainMatrix([[K.one] for _ in P], (len(P), 1), K))
        vals = {}
        for i, pp in enumerate(P):
            key = canon_unrooted(dual_tree(pp, k))
            vals.setdefault(key, [sp.factor(K.to_sympy(w[i, 0].element)), 0])[1] += 1
        for key, (v, c) in vals.items():
            print('  m=%d, tree %s, %d pairings: %s' % (m, key, c, v))

if __name__ == '__main__':
    print('symbolic values of w for m<=4:')
    symbolic()
    for N in [5, 7]:
        print('tree invariance and free multiplier structure, N=%d, m<=8:' % N)
        table = tree_table(N, 8)
        structure(N, table)
