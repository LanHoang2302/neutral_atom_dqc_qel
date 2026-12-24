"""Approximate generalized parameter-shift rule (arXiv:2505.18090, Eq. 5-7).

No state-vector gradients or finite differences are used by this rule.
The only quantum primitive required is expectation(x).
"""
import numpy as np

# Eq. 2510.20713 Appendix B: two experimental shift values.
SHIFTS = np.array([.90, 2.47])
# Our explicit pseudo-gap choice (not specified in the experimental paper).
# G_FM has active symmetric-subspace gaps near 1.91, 2.12, 4.03.
PSEUDO_GAPS = np.array([2., 4.])

def shift_weights(shifts=SHIFTS, pseudo_gaps=PSEUDO_GAPS):
    shifts = np.asarray(shifts, dtype=float)
    pseudo_gaps = np.asarray(pseudo_gaps, dtype=float)
    if shifts.ndim != 1 or shifts.shape != pseudo_gaps.shape:
        raise ValueError("One shift per pseudo-gap is required")
    matrix = 4 * np.sin(shifts[:, None]*pseudo_gaps[None, :]/2)
    # d = gamma^T M^-1 F => w = M^-T gamma, d = w^T F
    return np.linalg.solve(matrix.T, pseudo_gaps)

def derivative(expectation, x, shifts=SHIFTS, pseudo_gaps=PSEUDO_GAPS):
    x = np.asarray(x, dtype=float)
    weights = shift_weights(shifts, pseudo_gaps)
    return sum(w*(expectation(x+s)-expectation(x-s))
               for w, s in zip(weights, shifts))
