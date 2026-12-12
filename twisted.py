# twisted.py: integrals of ordered words u_{i_1j_1}...u_{i_kj_k} over O_N, its twist O_N',
# the half-liberation O_N^* and the free version O_N^+, computed exactly in N via the
# Weingarten formula, with the categories of all pairings, of the pairings joining odd and
# even positions, and of the noncrossing pairings, and with the sign (-1)^{n(i)+n(j)} for
# O_N'. Checks that the twist does not change the words made of even blocks u_{ij}^{2a},
# and that O_N^* gives the moduli integrals over U_N, for such words.
import sympy as sp
from itertools import combinations
N = sp.symbols('N')

def pairings(pts):
    if not pts:
        yield []
        return
    a = pts[0]
    for b in pts[1:]:
        rest = [x for x in pts if x not in (a, b)]
        for p in pairings(rest):
            yield [(a, b)]+p

def crossing(p):
    return any(a < c < b < d for (a, b) in p for (c, d) in p)

def category(k, name):
    P = list(pairings(list(range(k))))
    if name == 'free':
        P = [p for p in P if not crossing(p)]
    if name == 'half':
        P = [p for p in P if all((a+b) % 2 for a, b in p)]
    return P

def loops(p, q, k):
    par = list(range(k))
    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    for a, b in p+q:
        par[f(a)] = f(b)
    return len({f(x) for x in range(k)})

def delta(p, i):
    return all(i[a] == i[b] for a, b in p)

def nsign(i):
    return sum(1 for r, s in combinations(range(len(i)), 2) if i[r] < i[s])

def integral(word, name, Nval=N):
    k = len(word)
    i = [w[0] for w in word]; j = [w[1] for w in word]
    P = category(k, name)
    G = sp.Matrix(len(P), len(P), lambda a, b: sp.Integer(Nval)**loops(P[a], P[b], k) if Nval != N else N**loops(P[a], P[b], k))
    W = G.inv()
    val = sum(W[a, b] for a in range(len(P)) for b in range(len(P)) if delta(P[a], i) and delta(P[b], j))
    if name == 'twist':
        val *= (-1)**(nsign(i)+nsign(j))
    return sp.factor(sp.simplify(val))

def unitary_moduli(word, Nval=N):
    # integral over U_N of v_{w1} conj(v_{w2}) v_{w3} conj(v_{w4}) ..., via the
    # Weingarten formula for U_N, with pairings between odd and even positions
    k = len(word); P = category(k, 'half')
    G = sp.Matrix(len(P), len(P), lambda a, b: sp.Integer(Nval)**loops(P[a], P[b], k) if Nval != N else N**loops(P[a], P[b], k))
    W = G.inv(); i = [w[0] for w in word]; j = [w[1] for w in word]
    return sp.factor(sp.simplify(sum(W[a, b] for a in range(len(P)) for b in range(len(P)) if delta(P[a], i) and delta(P[b], j))))

if __name__ == '__main__':
    from itertools import groupby
    words = {'u11^4': [(1, 1)]*4,
             'u11^2u12^2': [(1, 1)]*2+[(1, 2)]*2,
             'u11^2u22^2': [(1, 1)]*2+[(2, 2)]*2,
             'u11u12u21u22': [(1, 1), (1, 2), (2, 1), (2, 2)],
             'u11u12u12u11': [(1, 1), (1, 2), (1, 2), (1, 1)],
             'u11^2u12^2u21^2': [(1, 1)]*2+[(1, 2)]*2+[(2, 1)]*2}
    for name, w in words.items():
        vals = [integral(w, c) for c in ['classical', 'twist', 'half', 'free']]
        print(name, '  O_N:', vals[0], '  twisted:', vals[1], '  half-liberated:', vals[2], '  free:', vals[3])
        if all(len(list(g)) % 2 == 0 for _, g in groupby(w)):
            assert sp.simplify(vals[0]-vals[1]) == 0
            assert sp.simplify(vals[2]-unitary_moduli(w)) == 0
    w = [(1, 1)]*2+[(1, 2)]*2+[(2, 1)]*2+[(2, 2)]*2
    for n in [8, 9, 10]:
        assert integral(w, 'classical', n) == integral(w, 'twist', n)
        assert integral(w, 'half', n) == unitary_moduli(w, n)
    print('even block words: twisted = classical, half-liberated = unitary moduli: ok')
