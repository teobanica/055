# spexamples.py: the 2x2 integrals of the quaternionic moduli over Sp_N, as
# rational functions of N, via the two-row formula with h=2, M=N-2, x ~ Beta(2,N-2).
import sympy as sp
N, x = sp.symbols('N x')

def two_row_sym(a, b, c, d, h, M):
    def Q(a, b):
        return sum(sp.rf(-a, r)*sp.rf(b+h, r)/(sp.rf(h, r)*sp.factorial(r))*x**r for r in range(a+1))
    poly = sp.Poly(sp.expand(Q(a, b)*Q(c, d)), x)
    e = 0
    for (r,), co in poly.terms():
        e += co*sp.rf(h, r)*sp.rf(M, b+d)/sp.rf(h+M, r+b+d)
    return sp.factor(sp.simplify(e*sp.rf(h, a)*sp.rf(h, b)*sp.rf(h, c)*sp.rf(h, d)/(sp.rf(M, a+c)*sp.rf(M, b+d))))

for t in [(1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2, 2)]:
    print('Sp', t, two_row_sym(*t, 2, N-2))
for t in [(1, 1, 1, 1)]:
    print('O ', t, two_row_sym(*t, sp.Rational(1, 2), (N-1)/2))
    print('U ', t, two_row_sym(*t, 1, N-1))
