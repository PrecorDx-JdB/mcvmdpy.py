# -*- coding: utf-8 -*-
"""
mcvmd — Variational Mode Decomposition for real and complex signals.

Two functions:

    vmd(f, alpha, tau, K, DC, init, tol)    — real-valued VMD
    mcvmd(f, alpha, tau, K, DC, init, tol)  — Modified Complex VMD

Usage::

    from mcvmd import vmd, mcvmd

    u, u_hat, omega    = vmd(real_signal,    alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
    q, q_hat, omega_q  = mcvmd(complex_signal, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)

Depends only on NumPy and SciPy.

References
----------
K. Dragomiretskiy and D. Zosso, "Variational Mode Decomposition,"
IEEE Trans. Signal Process., vol. 62, no. 3, pp. 531-544, 2014.

Q. Miao et al., "A Modified Complex Variational Mode Decomposition Method for
Analyzing Nonstationary Signals with the Low-Frequency Trend," Sensors 22(5),
1801, 2022. https://doi.org/10.3390/s22051801

Real-valued VMD based on PyVMD by Vinicius Rezende Carvalho
(https://github.com/vrcarva/vmdpy); complex extension after Miao et al.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

__all__ = ["vmd", "mcvmd"]
__version__ = "0.2.0"


def vmd(f, alpha, tau, K, DC, init, tol, Niter=500):
    """
    Variational Mode Decomposition of a real-valued 1-D signal.

    Parameters
    ----------
    f : 1-D array_like, real
        Input signal (odd lengths are truncated to even).
    alpha : float
        Bandwidth penalty (data-fidelity constraint); larger => narrower modes.
    tau : float
        Dual-ascent time-step (use 0 for noise-slack).
    K : int
        Number of modes to extract.
    DC : bool
        If true, the first mode is forced to DC (zero frequency).
    init : {0, 1, 2}
        Centre-frequency init: 0 = all at 0, 1 = uniform in [0, 0.5),
        2 = random log-uniform in [fs, 0.5).
    tol : float
        Convergence tolerance (typically 1e-7).
    Niter : int, optional
        Maximum number of iterations (default 500).

    Returns
    -------
    u : ndarray, shape (K, N)
        Time-domain modes.
    u_hat : ndarray, shape (N, K)
        Frequency-domain spectra of the modes.
    omega : ndarray, shape (K,)
        Estimated centre frequencies.
    """
    f = np.asarray(f, dtype=np.float64)
    if f.ndim != 1:
        raise ValueError(f"Expected 1-D input, got shape {f.shape}")
    if len(f) % 2:
        f = f[:-1]

    fs = 1.0 / len(f)

    # Mirror extension to reduce boundary effects
    ltemp = len(f) // 2
    f_mirr = np.concatenate([np.flip(f[:ltemp]), f, np.flip(f[-ltemp:])])

    T = len(f_mirr)
    freqs = np.arange(1, T + 1) / T - 0.5 - 1.0 / T
    Alpha = alpha * np.ones(K)

    # Centred spectrum, positive-frequency half only
    f_hat = np.fft.fftshift(np.fft.fft(f_mirr))
    f_hat_plus = f_hat.copy()
    f_hat_plus[: T // 2] = 0

    # Centre-frequency initialisation
    omega = np.zeros(K)
    if init == 1:
        omega[:] = (0.5 / K) * np.arange(K)
    elif init == 2:
        omega[:] = np.sort(
            np.exp(np.log(fs) + (np.log(0.5) - np.log(fs)) * np.random.rand(K))
        )
    if DC:
        omega[0] = 0

    u_hat = np.zeros((T, K), dtype=complex)
    lambda_hat = np.zeros(T, dtype=complex)
    pos = T // 2

    uDiff = tol + np.spacing(1)
    n = 0
    while uDiff > tol and n < Niter:
        u_hat_prev = u_hat.copy()

        # One Gauss-Seidel sweep over the K modes
        sum_uk = u_hat.sum(axis=1)
        for k in range(K):
            sum_uk -= u_hat[:, k]
            u_hat[:, k] = (f_hat_plus - sum_uk - lambda_hat / 2) / (
                1.0 + Alpha[k] * (freqs - omega[k]) ** 2
            )
            if not (DC and k == 0):
                mag2 = np.abs(u_hat[pos:, k]) ** 2
                den = mag2.sum()
                if den > 0:
                    omega[k] = (freqs[pos:] * mag2).sum() / den
            sum_uk += u_hat[:, k]

        # Dual ascent + convergence check
        lambda_hat += tau * (u_hat.sum(axis=1) - f_hat_plus)
        uDiff = (np.abs(u_hat - u_hat_prev) ** 2).sum() / T
        n += 1

    # Rebuild full symmetric spectrum from the positive half
    u_hat_full = np.zeros((T, K), dtype=complex)
    u_hat_full[pos:, :] = u_hat[pos:, :]
    u_hat_full[1:pos, :] = np.conj(u_hat[pos + 1 :, :][::-1, :])
    u_hat_full[0, :] = np.conj(u_hat_full[T - 1, :])

    u = np.zeros((K, T))
    for k in range(K):
        u[k, :] = np.real(np.fft.ifft(np.fft.ifftshift(u_hat_full[:, k])))
    u = u[:, T // 4 : 3 * T // 4]  # remove mirror

    u_hat_out = np.zeros((u.shape[1], K), dtype=complex)
    for k in range(K):
        u_hat_out[:, k] = np.fft.fftshift(np.fft.fft(u[k, :]))

    return u, u_hat_out, omega


def mcvmd(f, alpha, tau, K, DC, init, tol):
    """
    Modified Complex Variational Mode Decomposition of a complex 1-D signal.

    Upsamples and frequency-shifts the signal to an analytic form, runs standard
    VMD on the real part, then reconstructs complex modes (Miao et al., 2022).

    Parameters
    ----------
    f : 1-D array_like, complex
        Input complex signal.
    alpha, tau, K, DC, init, tol
        As in :func:`vmd`.

    Returns
    -------
    q : ndarray, shape (K, N)
        Complex-valued time-domain modes.
    q_hat : ndarray, shape (N, K)
        Spectra of the complex modes.
    omega_q : ndarray, shape (K,)
        Estimated mode centre frequencies (after demodulation).
    """
    f = np.asarray(f)
    if not np.iscomplexobj(f):
        raise TypeError("Input signal f must be complex-valued.")
    if f.ndim != 1:
        raise ValueError(f"Expected 1-D input, got shape {f.shape}")

    N_orig = len(f)

    # Step 1: mirror extension + upsample x2 via frequency-domain zero-padding
    ltemp = N_orig // 2
    f_mirrored = np.concatenate(
        [np.conj(np.flip(f[:ltemp])), f, np.conj(np.flip(f[-ltemp:]))]
    )
    N_mirrored = len(f_mirrored)

    X_e = np.fft.fft(f_mirrored)
    X_ez = np.concatenate(
        [X_e[: N_mirrored // 2], np.zeros(N_mirrored, dtype=X_e.dtype), X_e[N_mirrored // 2 :]]
    )
    x_ez = 2 * np.fft.ifft(X_ez)
    x_upsampled = x_ez[N_mirrored // 2 : N_mirrored // 2 + N_mirrored]

    # Step 2: frequency-shift to make the signal analytic
    n_up = np.arange(len(x_upsampled))
    x_shifted = x_upsampled * np.exp(1j * 2 * np.pi * n_up / 4)

    # Step 3: standard VMD on the real part
    u, _, _ = vmd(np.real(x_shifted), alpha, tau, K, DC, init, tol)

    # Step 4: reconstruct complex modes and downsample to the original rate
    demod = np.exp(-1j * 2 * np.pi * n_up / 4)
    # hilbert() operates row-wise (axis=-1), giving the analytic signal of each mode
    z = hilbert(u, axis=-1) * demod
    q = z[:, 1::2]

    q_hat = np.zeros((q.shape[1], K), dtype=complex)
    for k in range(K):
        q_hat[:, k] = np.fft.fftshift(np.fft.fft(q[k, :]))

    # Centre frequency of each mode = spectral centroid over the *full*
    # spectrum.  Complex modes may sit at negative frequencies, so (unlike
    # real-valued VMD) the whole band [-0.5, 0.5) must be used, not just the
    # positive half.
    omega_q = np.zeros(K)
    freqs = np.fft.fftshift(np.fft.fftfreq(q.shape[1]))
    for k in range(K):
        spec = np.abs(q_hat[:, k]) ** 2
        denom = spec.sum()
        if denom > 0:
            omega_q[k] = np.dot(freqs, spec) / denom

    return q, q_hat, omega_q
