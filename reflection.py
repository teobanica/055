# reflection.py: Poisson conditioning for the reflection groups S_N, H_N, H_N^s, K_N.
# The entries are compound Poisson variables, with counts c ~ Poisson(lambda) and
# jumps uniform on the s-th roots of unity; conditioning the count matrix to be
# the first p rows of a permutation matrix gives the first p rows of H_N^s.
# (1) the torus Fourier formula, via coefficient extraction, against brute force;
# (2) the moments of the entries, as sums over partitions with balanced blocks,
#     against direct computation (Bell numbers at s=1).
import cmath
from fractions import Fraction as Fr
from itertools import permutations, product
from math import factorial

def root_moment(s, a, b):
    # E[g^a gbar^b] for g uniform on the s-th roots of unity
    return 1 if (a-b) % s == 0 else 0

def brute(N, s, A, B):
    # integral over H_N^s of prod u_ij^{A_ij} ubar_ij^{B_ij}, first p rows
    p = len(A)
    tot = 0
    cnt = 0
    for sig in permutations(range(N)):
        for ph in product(range(s), repeat=N):
            v = 1
            for i in range(p):
                for j in range(N):
                    if A[i][j] or B[i][j]:
                        if sig[i] != j:
                            v = 0; break
                        v *= cmath.exp(2j*cmath.pi*ph[i]*(A[i][j]-B[i][j])/s)
                if v == 0:
                    break
            tot += v; cnt += 1
    return tot/cnt

def torus(N, s, A, B, lam=Fr(1)):
    # coefficient of z_1...z_p in prod_j Phi_j(z), with
    # Phi_j(z) = f_j(0) + lam sum_i z_i E[f_j(g e_i)], normalized by f=1
    p = len(A)
    poly = {(): Fr(1)}   # monomials = sorted tuples of row indices used
    for j in range(N):
        zero = 1 if all(A[i][j] == 0 and B[i][j] == 0 for i in range(p)) else 0
        lin = []
        for i in range(p):
            others = all(A[r][j] == 0 and B[r][j] == 0 for r in range(p) if r != i)
            lin.append(lam*root_moment(s, A[i][j], B[i][j]) if others else 0)
        new = {}
        for mono, c in poly.items():
            if zero:
                new[mono] = new.get(mono, 0)+c
            for i in range(p):
                if lin[i] and i not in mono:
                    m2 = tuple(sorted(mono+(i,)))
                    new[m2] = new.get(m2, 0)+c*lin[i]
        poly = new
    full = tuple(range(p))
    norm = Fr(factorial(N), factorial(N-p))*lam**p
    return poly.get(full, 0)/norm

def set_partitions(pts):
    if not pts:
        yield []
        return
    first, rest = pts[0], pts[1:]
    for p in set_partitions(rest):
        for k in range(len(p)):
            yield p[:k]+[[first]+p[k]]+p[k+1:]
        yield [[first]]+p

def moment_partitions(s, a, b, lam):
    pts = [1]*a+[-1]*b
    tot = 0
    for p in set_partitions(list(range(a+b))):
        w = lam**len(p)
        for blk in p:
            if sum(pts[t] for t in blk) % s:
                w = 0; break
        tot += w
    return tot

def moment_direct(s, a, b, lam, K=60):
    # E[x^a xbar^b], x = sum of c ~ Poisson(lam) uniform s-th roots: exact via
    # the multinomial distribution of the jumps among the s roots
    from math import comb, exp
    tot = 0
    for c in range(K):
        pc = exp(-lam)*lam**c/factorial(c)
        # average of x^a xbar^b over the s^c jump sequences, via moments of x
        if c == 0:
            m = 1 if a+b == 0 else 0
        else:
            m = 0
            for ks in product(range(c+1), repeat=s):
                if sum(ks) != c:
                    continue
                mult = factorial(c)
                for kk in ks:
                    mult //= factorial(kk)
                x = sum(kk*cmath.exp(2j*cmath.pi*r/s) for r, kk in enumerate(ks))
                m += mult*x**a*x.conjugate()**b
            m /= s**c
        tot += pc*m
    return tot

if __name__ == '__main__':
    tests = [(4, 1, [[1, 1, 0, 0]], [[0, 0, 0, 0]]),
             (4, 1, [[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 0]]),
             (3, 2, [[2, 0, 0], [0, 2, 0]], [[0, 0, 0], [0, 0, 0]]),
             (3, 2, [[1, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 0]]),
             (3, 3, [[3, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 1, 0]]),
             (3, 3, [[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 1, 0]]),
             (3, 3, [[2, 1, 0]], [[0, 0, 0]])]
    for N, s, A, B in tests:
        print('N=%d s=%d  torus %s  brute %.6f' % (N, s, torus(N, s, A, B), brute(N, s, A, B).real))
    print('moments of the entries: partitions vs direct')
    for s, a, b in [(1, 3, 0), (1, 4, 0), (2, 4, 0), (2, 3, 1), (3, 3, 0), (3, 2, 2), (4, 2, 2)]:
        print('  s=%d a=%d b=%d  partitions %.6f  direct %.6f' % (s, a, b, moment_partitions(s, a, b, 1.3), moment_direct(s, a, b, 1.3).real))
    print('Bell numbers:', [moment_partitions(1, n, 0, 1) for n in range(8)])
