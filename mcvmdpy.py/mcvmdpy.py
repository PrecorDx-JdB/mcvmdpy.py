# -*- coding: utf-8 -*-
"""
MCVMD: Modified Complex Variational Mode Decomposition
Based on the paper: "A Modified Complex Variational Mode Decomposition
Method for Analyzing Nonstationary Signals with the Low-Frequency Trend"
by Miao, et al. (2022). doi: 10.3390/s22051801

This implementation adapts the real-valued VMD algorithm to handle
complex-valued signals according to the MCVMD methodology.

Adapting original VMD code by Vinícius Rezende Carvalho, by Jaap de Bruin.

"""
import numpy as np

def MCVMD(f, alpha, tau, K, DC, init, tol):
    """
    u, u_hat, omega = MCVMD(f, alpha, tau, K, DC, init, tol)
    Modified Complex Variational Mode Decomposition
    
    This method extends VMD to complex-valued signals by upsampling and
    frequency-shifting the signal to make it analytic, applying standard VMD to
    its real part, and then reversing the process to obtain complex modes.
    This approach avoids the artificial separation of positive and negative
    frequencies seen in conventional CVMD.
    
    Reference:
    Miao, Q.; Shu, Q.; Wu, B.; Sun, X.; Song, K. A Modified
    Complex Variational Mode Decomposition Method for
    Analyzing Nonstationary Signals with the Low-Frequency Trend.
    Sensors 2022, 22, 1801. https://doi.org/10.3390/s22051801
    
    Input and Parameters:
    ---------------------
    f       - The time domain signal (1D complex-valued numpy array) to be decomposed.
    alpha   - The balancing parameter of the data-fidelity constraint.
    tau     - Time-step of the dual ascent (pick 0 for noise-slack).
    K       - The number of modes to be recovered.
    DC      - True if the first mode is constrained to be DC (0-freq).
    init    - 0 = all omegas start at 0; 1 = all omegas start uniformly distributed;
              2 = all omegas initialized randomly.
    tol     - Tolerance of convergence criterion; typically around 1e-7.

    Output:
    -------
    u       - The collection of decomposed complex modes (complex-valued).
    u_hat   - Spectra of the complex modes.
    omega   - Estimated mode center-frequencies (after demodulation).
    """
    
    if not np.iscomplexobj(f):
        raise TypeError("Input signal f must be a complex-valued numpy array.")

    # Get original signal length
    N_orig = len(f)

    # --- Step 1: Upsampling (Section 4.1, Equations 13-20) ---
    # The paper uses mirror extension to handle boundary effects.
    # Here we extend the complex signal.
    ltemp = N_orig // 2
    f_mirrored = np.concatenate([np.conj(np.flip(f[:ltemp])), f, np.conj(np.flip(f[-ltemp:]))])
    N_mirrored = len(f_mirrored) # Should be 2 * N_orig if N_orig is even

    # FFT of the mirrored signal
    X_e = np.fft.fft(f_mirrored)

    # Zero-padding in the frequency domain to upsample by a factor of 2
    N_padded = N_mirrored * 2
    X_ez = np.concatenate([X_e[:N_mirrored//2], 
                           np.zeros(N_mirrored), 
                           X_e[N_mirrored//2:]])
    
    # Inverse FFT to get upsampled time-domain signal
    # The factor of 2 is to preserve amplitude, as per Equation (19) [cite: 238]
    x_ez = 2 * np.fft.ifft(X_ez)
    
    # Remove mirrored parts to get the upsampled signal x_z(n)
    x_upsampled = x_ez[N_mirrored//2 : N_mirrored//2 + N_padded//2]

    # --- Step 2: Frequency Shifting (Section 4.1, Equation 21) ---
    # Shift the spectrum to make the signal analytic (positive frequencies only)
    N_upsampled = len(x_upsampled)
    n_upsampled = np.arange(N_upsampled)
    modulator = np.exp(1j * 2 * np.pi * n_upsampled / 4)
    x_shifted = x_upsampled * modulator # This is x_zs(n)
    
    # --- Step 3: Get Real-Valued Data for VMD (Section 4.1, Equation 22) ---
    f_for_vmd = np.real(x_shifted) # This is x_zsr(n)

    ###########################################################################
    # --- Step 4: Apply Standard VMD Core Algorithm ---
    # The following code is the core of the original VMD function, now applied
    # to the pre-processed real-valued signal `f_for_vmd`.
    
    # Period and sampling frequency of input signal
    T = len(f_for_vmd)
    fs = 1./T
    
    # Spectral Domain discretization
    freqs = np.arange(T)/T - 0.5 - (1/T)

    # Maximum number of iterations
    Niter = 500
    Alpha = alpha * np.ones(K)
    
    # Construct and center f_hat
    f_hat = np.fft.fftshift(np.fft.fft(f_for_vmd))
    f_hat_plus = np.copy(f_hat)
    f_hat_plus[:T//2] = 0

    # Initialization of omega_k
    omega_plus = np.zeros([Niter, K])
    if init == 1:
        for i in range(K):
            omega_plus[0,i] = (0.5/K) * i
    elif init == 2:
        omega_plus[0,:] = np.sort(np.exp(np.log(fs) + (np.log(0.5)-np.log(fs))*np.random.rand(1,K)))
    
    if DC:
        omega_plus[0,0] = 0
    
    lambda_hat = np.zeros([Niter, T], dtype=complex)
    uDiff = tol + np.spacing(1)
    n = 0
    sum_uk = 0
    u_hat_plus = np.zeros([Niter, T, K], dtype=complex)

    # Main loop for iterative updates
    while (uDiff > tol and n < Niter - 1):
        k = 0
        sum_uk = u_hat_plus[n,:,K-1] + sum_uk - u_hat_plus[n,:,0]
        u_hat_plus[n+1,:,k] = (f_hat_plus - sum_uk - lambda_hat[n,:]/2) / (1. + Alpha[k] * (freqs - omega_plus[n,k])**2)
        if not DC:
            omega_plus[n+1,k] = np.dot(freqs[T//2:T], (abs(u_hat_plus[n+1, T//2:T, k])**2)) / np.sum(abs(u_hat_plus[n+1,T//2:T,k])**2)

        for k in range(1,K):
            sum_uk = u_hat_plus[n+1,:,k-1] + sum_uk - u_hat_plus[n,:,k]
            u_hat_plus[n+1,:,k] = (f_hat_plus - sum_uk - lambda_hat[n,:]/2) / (1 + Alpha[k]*(freqs - omega_plus[n,k])**2)
            omega_plus[n+1,k] = np.dot(freqs[T//2:T],(abs(u_hat_plus[n+1, T//2:T, k])**2)) / np.sum(abs(u_hat_plus[n+1,T//2:T,k])**2)
            
        lambda_hat[n+1,:] = lambda_hat[n,:] + tau * (np.sum(u_hat_plus[n+1,:,:], axis=1) - f_hat_plus)
        n += 1
        uDiff = np.spacing(1)
        for i in range(K):
            uDiff += (1/T) * np.dot((u_hat_plus[n,:,i] - u_hat_plus[n-1,:,i]), np.conj(u_hat_plus[n,:,i] - u_hat_plus[n-1,:,i]))
        uDiff = np.abs(uDiff)
        
    Niter = min(Niter, n)
    omega = omega_plus[:Niter,:]
    ###########################################################################

    # --- Step 5: Reconstruct Complex Modes (Post-processing) ---
    # (Section 4.1, Equations 24-26)
    
    u_final_modes = np.zeros([N_orig, K], dtype=complex)
    
    for k in range(K):
        # Reconstruct the analytic signal y_i(n) for each mode
        u_hat_k_plus = u_hat_plus[Niter-1, :, k]
        u_hat_k = np.zeros(T, dtype=complex)
        u_hat_k[T//2:] = u_hat_k_plus[T//2:]
        # The analytic signal spectrum is one-sided. Multiply by 2 to conserve energy.
        u_hat_k[T//2:] *= 2 
        
        # Get analytic mode in time domain
        y_k = np.fft.ifft(np.fft.ifftshift(u_hat_k))
        
        # Demodulate (frequency shift back)
        demodulator = np.exp(-1j * 2 * np.pi * n_upsampled / 4)
        z_k = y_k * demodulator
        
        # Downsample to original signal length
        # Standard interpolation reversal takes even samples.
        # The paper's Equation (26) suggests z(2n+1), which is odd samples[cite: 268].
        # This would introduce a half-sample shift. We use the standard even
        # sampling which corresponds to the original sample points.
        q_k = z_k[::2]
        
        # Ensure final mode has the original length
        u_final_modes[:, k] = q_k[:N_orig]

    # Recompute spectra for the final complex modes
    u_hat_final = np.zeros([N_orig, K], dtype=complex)
    for k in range(K):
        u_hat_final[:, k] = np.fft.fftshift(np.fft.fft(u_final_modes[:, k]))
        
    # Adjust final omega values by subtracting the shift amount (0.25)
    # The VMD core found omegas in the shifted [0, 1] range. We shift them back.
    final_omega = omega[-1,:] - 0.25

    return u_final_modes, u_hat_final, final_omega