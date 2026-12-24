"""Two-Rydberg-atom state-vector emulator (paper Eq. 3--6).

Basis: |g>=(1,0), |r>=(0,1); Z|g>=-|g>, Z|r>=+|r>.
With this basis Y has the opposite sign to the usual computational-basis Y.
All Hamiltonian frequencies are angular frequencies in rad/us, time in us.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.linalg import expm

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, 1j], [-1j, 0]], dtype=complex)
Z = np.diag([-1., 1.]).astype(complex)
N = (I + Z) / 2
XS = np.kron(X, I) + np.kron(I, X)
YS = np.kron(Y, I) + np.kron(I, Y)
ZS = np.kron(Z, I) + np.kron(I, Z)
NN = np.kron(N, N)
GROUND = np.array([1., 0., 0., 0.], dtype=complex)

@dataclass
class NeutralAtomModel:
    omega: float = 9.0
    distance: float = 8.7
    c6: float = 2 * np.pi * 138_000.0  # GHz -> MHz (1/us)
    delay_us: float = 0.160   # approximate from Fig. 1c
    delay_detuning: float = -10.5  # approximate from Fig. 1c, rad/us

    @property
    def interaction(self):
        return self.c6 / self.distance**6

    def hamiltonian(self, phase=0., detuning=0., drive=None):
        if drive is None:
            drive = self.omega
        return (drive / 2 * (np.cos(phase)*XS - np.sin(phase)*YS)
                - detuning / 2 * ZS + self.interaction * NN)

    @cached_property
    def generator(self):
        return 2 / self.omega * self.hamiltonian()

    @cached_property
    def spectrum(self):
        return np.linalg.eigh(self.generator)

    @cached_property
    def gap_spectrum(self):
        e, _ = self.spectrum
        return np.unique(np.round([v-u for u in e for v in e
                                    if v-u > 1e-10], 10))

    @cached_property
    def delay_operator(self):
        return expm(-1j * self.delay_us * self.hamiltonian(
            detuning=self.delay_detuning, drive=0.))

    def _state_terms(self, x, theta, duration_us=.200):
        """Prepare an encoding pulse and one variational pulse."""
        x = np.asarray(x, dtype=float)
        flat = x.reshape(-1)
        if np.any(flat < 0):
            raise ValueError("A negative x would require a negative pulse duration")
        e, U = self.spectrum
        amplitude = U.conj().T @ GROUND
        terms = np.exp(-.5j * e[:, None] * flat) * amplitude[:, None]
        ansatz = expm(-1j * duration_us * self.hamiltonian(phase=theta))
        transform = ansatz @ self.delay_operator @ U
        return transform, terms, e, x.shape

    def state_and_derivative(self, x, theta, duration_us=.200):
        """Exact state/derivative for validation only; not used for DQC or QEL."""
        transform, terms, e, shape = self._state_terms(x,theta,duration_us)
        psi = transform @ terms
        dpsi = transform @ (-.5j * e[:, None] * terms)
        return psi, dpsi, shape

    def expectation(self, x, theta, duration_us=.200):
        transform, terms, _, shape = self._state_terms(x,theta,duration_us)
        psi = transform @ terms
        return np.real(np.sum(psi.conj() * (ZS @ psi), axis=0)).reshape(shape)

    def exact_derivative(self, x, theta, duration_us=.200):
        psi, dpsi, shape = self.state_and_derivative(x, theta, duration_us)
        return (2*np.real(np.sum(psi.conj() * (ZS @ dpsi), axis=0))).reshape(shape)
