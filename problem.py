"""ODE, collocation points and analytical validation from Appendix A."""
import numpy as np

DOMAIN = (2., 8.)
BOUNDARY = 6.516
COLLOCATION = np.array([2.614,3.328,4.042,4.757,5.471,6.185,6.900,7.614])
THETA_GRID = np.array([.70,1.40,2.09,2.79,3.49,4.19,4.88,5.58,6.28])
QEL_EXTRA = np.array([4.519,4.995,5.233,5.709,5.947])
QEL_POINTS = np.sort(np.r_[COLLOCATION,QEL_EXTRA])
COEFF = np.array([63.1,-857.7,4503.2,-11823.4,16477.2,-11615.9,3253.3])
INTEGRAL = np.r_[0., 8*COEFF/np.arange(1,8)]

def rhs(x):
    return np.polynomial.polynomial.polyval(np.asarray(x)/8, COEFF)

def analytic_solution(x):
    return (np.polynomial.polynomial.polyval(np.asarray(x)/8, INTEGRAL)
            - np.polynomial.polynomial.polyval(BOUNDARY/8, INTEGRAL))

def analytic_minimum():
    roots = np.polynomial.polynomial.polyroots(COEFF)*8
    candidates = np.r_[DOMAIN, roots.real[(abs(roots.imag)<1e-8) &
                       (roots.real>DOMAIN[0]) & (roots.real<DOMAIN[1])]]
    return float(candidates[np.argmin(analytic_solution(candidates))])
