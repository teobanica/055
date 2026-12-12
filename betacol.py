# betacol.py: checks the column factor of the two-row formula, for beta=1,2,4.
# (X,Y) are real Gaussian vectors in R^beta, with E[XX^t]=E[YY^t]=(1-x)I and
# E[XY^t]=i sqrt(x(1-x))I, and we check that
# E|X|^{2a}|Y|^{2b} = 2^{a+b}(h)_a(h)_b(1-x)^b 2F1(-a,b+h;h;x), with h=beta/2.
import sympy as sp

x, s, u = sp.symbols('x s u')

def moments(beta, n):
    # E exp(s|X|^2+u|Y|^2) = det(1-2 Sigma diag(s,u))^{-beta/2}, per coordinate pair
    d = (1-2*s*(1-x))*(1-2*u*(1-x)) + 4*x*(1-x)*s*u
    g = sp.series(sp.series(d**sp.Rational(-beta, 2), s, 0, n+1).removeO(), u, 0, n+1).removeO()
    return sp.expand(g)

def hyp(a, b, h):
    return sum(sp.rf(-a, r)*sp.rf(b+h, r)/(sp.rf(h, r)*sp.factorial(r))*x**r for r in range(a+1))

ok = True
for beta in [1, 2, 4]:
    h = sp.Rational(beta, 2)
    n = 4
    g = moments(beta, n)
    for a in range(n+1):
        for b in range(n+1):
            coef = g.coeff(s, a).coeff(u, b)*sp.factorial(a)*sp.factorial(b)
            pred = 2**(a+b)*sp.rf(h, a)*sp.rf(h, b)*(1-x)**b*hyp(a, b, h)
            if sp.simplify(coef-pred) != 0:
                ok = False
                print('fail', beta, a, b)
print('column factors, beta=1,2,4, a,b<=4:', 'ok' if ok else 'FAIL')
