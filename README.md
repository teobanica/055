# Gaussian conditioning for compact Lie group integrals

**Teo 2.1 and Claude 5.5** — December 2026

## Summary

We show that the Gaussian conditioning method for the polynomial integrals over the orthogonal and unitary groups extends to the other basic compact Lie groups. The main results are as follows:

- **Uniform theory for O_N, U_N, Sp_N.** With β = 1, 2, 4, the first rows are Gaussian matrices over R, C, H conditioned by their Gram matrix, and the two-row integrals of the moduli are given by balanced 4F3 series with parameter β/2. The 2×2 integrals over Sp_N are, up to a factor, the unitary integrals over U_{N-2} with an extra mixed factor.
- **Bistochastic groups B_N, C_N.** There is an extra linear multiplier. The integrals of the products of the 2k-th powers over the first row of B_N see whether N is a square, and those over the first 2 or 3 rows see whether N = 4m². For N = 2M with M ≥ 3 odd, the 2-row maximum for B_N is at most the 3-row maximum for O_N, with equality precisely at N = 4m² ± 2.
- **Reflection groups S_N, H_N^s.** The Gaussian variables are replaced by compound Poisson variables, and the conditioning is on the counts.
- **Easiness.** The Weingarten function summed over one side is a multiplier integral.
- **Free orthogonal group O_N^+.** The one-row Weingarten function summed over one side depends only on the dual tree of the pairing, and is computed by an Askey-Wilson functional and a primitive of a divided difference operator on a conic, which is tridiagonal in the orthogonal polynomials, with explicit coefficients in terms of N = q + 1/q. The twisted and half-liberated cases are covered too.

## Contents

- `055.pdf`, `055.tex`: the paper
- the Python programs below, used for the computations in the paper

## Programs

| File | Content | Section |
|---|---|---|
| `betacol.py` | column factors of the two-row Gaussian conditioning, β = 1, 2, 4 | 2 |
| `racahbeta.py` | the two-row formula versus the balanced 4F3 series, 3840 cases | 3 |
| `spwg.py` | exact Weingarten computations over Sp_N, N = 4, 6, 8, 10 | 3 |
| `spexamples.py` | symbolic 2×2 integrals over Sp_N, O_N, U_N | 3 |
| `bistochastic.py` | one-row formula over B_N, maxima, Laplace asymptotics, Monte Carlo | 4, 5 |
| `rounding.py` | the optimal number of negative entries, exact check for N = 3, ..., 99 | 5 |
| `hadamard.py` | symplectic Hadamard points, rows of B_N with entries ±1/√N, the points at N = 4m² ± 2 | 5 |
| `reflection.py` | Fourier formulae on tori and partition moments for reflection groups | 6 |
| `weingarten.py` | the Weingarten function as a multiplier integral, 504 cases | 7 |
| `free.py` | row-summed Weingarten function of O_N^+, tree invariance up to 8 blocks | 8 |
| `freejacobi.py` | tree invariance up to 10 blocks, N = 4, ..., 40, fits of the functional and covariance | 8 |
| `freeproof.py` | the divided difference operator, Gram equations, Jacobi parameters, Askey-Wilson check | 8 |
| `twisted.py` | integrals over O_N, O_N', O_N^*, O_N^+ | 8 |

## Running the code

Python 3 with sympy, mpmath, numpy and scipy. Each program runs on its own, for instance `python3 freeproof.py`, and prints its checks. All programs run in seconds or minutes, freejacobi.py being the longest, at about 10 minutes.
