# racahbeta.py: the 2x2 integrals of the moduli, for beta=1,2,4 (O_N, U_N, Sp_N).
# Two-row formula: (M)_{a+c}(M)_{b+d} I / ((h)_a(h)_b(h)_c(h)_d) = E[Q_ab Q_cd],
# with h=beta/2, M=beta(n-1)/2, x ~ Beta(h,M), Q_ab=(1-x)^b 2F1(-a,b+h;h;x),
# n being the number of columns over R,C,H (n=N, N, N/2).
# Checked against the balanced 4F3 formula with parameter h.
from fractions import Fraction as Fr
from itertools import product

def rf(x, n):
    r = Fr(1)
    for i in range(n):
        r *= x+i
    return r

def fact(n):
    return rf(Fr(1), n)

def beta_moment(h, M, r, s):
    # E[x^r (1-x)^s] for x ~ Beta(h,M)
    return rf(h, r)*rf(M, s)/rf(h+M, r+s)

def Q(a, b, h):
    # coefficients of 2F1(-a,b+h;h;x) as polynomial in x
    return [rf(Fr(-a), r)*rf(b+h, r)/(rf(h, r)*fact(r)) for r in range(a+1)]

def two_row(a, b, c, d, h, M):
    qa, qc = Q(a, b, h), Q(c, d, h)
    e = Fr(0)
    for r, ca in enumerate(qa):
        for t, cc in enumerate(qc):
            e += ca*cc*beta_moment(h, M, r+t, b+d)
    return e*rf(h, a)*rf(h, b)*rf(h, c)*rf(h, d)/(rf(M, a+c)*rf(M, b+d))

def racah(a, b, c, d, h, M, U):
    # P * 4F3(-a,-c,M+b+d,U ; M+b,M+d,1-h-a-c ; 1), U=beta(n-2)/2, D=beta n/2
    D = M+h
    S = a+b+c+d
    P = rf(h, b)*rf(h, d)*rf(h, a+c)*rf(M+b, c)*rf(M+d, a)/(rf(M, a+c)*rf(D, S))
    f = Fr(0)
    for r in range(min(a, c)+1):
        f += rf(Fr(-a), r)*rf(Fr(-c), r)*rf(M+b+d, r)*rf(U, r)/(rf(M+b, r)*rf(M+d, r)*rf(1-h-a-c, r)*fact(r))
    return P*f

if __name__ == '__main__':
    count = 0
    for beta in [1, 2, 4]:
        h = Fr(beta, 2)
        ns = [3, 4, 5, 7, 10] if beta < 4 else [2, 3, 4, 5, 7]
        for n in ns:
            M = h*(n-1)
            U = h*(n-2)
            for a, b, c, d in product(range(4), repeat=4):
                if beta == 4 and n == 2 and False:
                    pass
                lhs = two_row(a, b, c, d, h, M)
                rhs = racah(a, b, c, d, h, M, U)
                assert lhs == rhs, (beta, n, a, b, c, d, lhs, rhs)
                count += 1
    print('two-row formula = balanced 4F3 with parameter beta/2:', count, 'cases ok')
    # examples
    for beta, name in [(1, 'O'), (2, 'U'), (4, 'Sp')]:
        h = Fr(beta, 2)
        print(name, [str(two_row(1, 1, 1, 1, h, h*(n-1))) for n in [2, 3, 4, 5]])
