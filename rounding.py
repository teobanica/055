# rounding.py: the optimal number b of negative entries in Theorem 5.1 is the integer
# closest to (N-sqrt(N))/2, checked for N=3..99 in exact integer arithmetic. Each radical
# in alpha_b, beta_b is bounded between consecutive multiples of 2^-64, and after
# multiplying by (N 2^64)^(2N) the bounds for prod alpha^(2a) beta^(2b) are integers;
# the lower bound at the nearest integer must beat the upper bounds at all other b.
# The case N>=100 is covered by the curvature argument in the text.
from math import isqrt
from fractions import Fraction

def nearest(N):
    # integer closest to (N-sqrt N)/2; sqrt N is known within 10^-20, and no ties occur
    root = Fraction(isqrt(N*10**40), 10**20)
    return round((N-root)/2)

def bounds(N, b, scale=2**64):
    a = N-b
    u = scale+isqrt((N-1)*b*scale**2//a)       # N alpha_b, scaled, lower bound
    v = isqrt((N-1)*a*scale**2//b)-scale       # N beta_b, scaled, lower bound
    return u**(2*a)*v**(2*b), (u+1)**(2*a)*(v+1)**(2*b)

if __name__ == '__main__':
    for N in range(3, 100):
        w = nearest(N)
        lo = bounds(N, w)[0]
        assert all(lo > bounds(N, b)[1] for b in range(1, N-1) if b != w), N
    print('N=3..99: the optimal b is unique, and is the integer closest to (N-sqrt N)/2')
