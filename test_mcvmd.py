"""Tests for the real-valued vmd and complex-valued mcvmd decompositions.

Run from this folder with::

    pytest
"""

from __future__ import annotations

import numpy as np
import pytest

from mcvmd import mcvmd, vmd


def _real_signal(T=1000):
    """Three-component cosine signal with known frequencies."""
    t = np.linspace(0, 1, T, endpoint=False)
    return (
        np.cos(2 * np.pi * 5 * t)
        + 0.5 * np.cos(2 * np.pi * 20 * t)
        + 0.3 * np.cos(2 * np.pi * 50 * t)
    )


def _complex_signal(T=1000):
    """Three-component complex-exponential signal."""
    t = np.linspace(0, 1, T, endpoint=False)
    return (
        np.exp(1j * 2 * np.pi * 5 * t)
        + 0.8 * np.exp(1j * 2 * np.pi * 20 * t)
        + 0.5 * np.exp(1j * 2 * np.pi * 50 * t)
    )


class TestVMD:
    def test_output_shapes(self):
        f = _real_signal(200)
        u, u_hat, omega = vmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        assert u.shape == (3, 200)
        assert u_hat.shape == (200, 3)
        assert omega.shape == (3,)

    def test_reconstruction(self):
        f = _real_signal()
        u, _, _ = vmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        error = np.linalg.norm(f - u.sum(axis=0)) / np.linalg.norm(f)
        assert error < 0.05, f"Reconstruction error too high: {error:.4f}"

    def test_frequencies_recovered(self):
        """The three known tones (5, 20, 50 Hz) should be recovered.

        VMD does not guarantee modes are returned in ascending frequency order,
        so compare the sorted centre frequencies against the expected values.
        """
        f = _real_signal()
        _, _, omega = vmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        expected = np.array([5, 20, 50]) / 1000.0  # normalised frequencies
        assert np.allclose(np.sort(omega), expected, atol=1e-3), (
            f"Recovered frequencies {np.sort(omega)} != {expected}"
        )

    def test_single_mode(self):
        f = _real_signal()
        u, _, omega = vmd(f, alpha=2000, tau=0, K=1, DC=0, init=1, tol=1e-7)
        assert u.shape[0] == 1
        assert omega.shape == (1,)

    def test_dc_mode(self):
        t = np.linspace(0, 1, 500, endpoint=False)
        f = 2.0 + np.cos(2 * np.pi * 10 * t)
        _, _, omega = vmd(f, alpha=2000, tau=0, K=2, DC=True, init=1, tol=1e-7)
        assert omega[0] == pytest.approx(0.0, abs=1e-6), "DC mode should be at frequency 0"

    def test_odd_length_handled(self):
        """Odd-length signals should be silently truncated."""
        f = _real_signal(201)
        u, _, _ = vmd(f, alpha=2000, tau=0, K=2, DC=0, init=1, tol=1e-7)
        assert u.shape[1] == 200

    def test_1d_required(self):
        with pytest.raises(ValueError, match="1-D"):
            vmd(np.zeros((10, 2)), alpha=2000, tau=0, K=2, DC=0, init=1, tol=1e-7)

    @pytest.mark.parametrize("init", [0, 1, 2])
    def test_all_inits_converge(self, init):
        f = _real_signal()
        u, _, _ = vmd(f, alpha=2000, tau=0, K=3, DC=0, init=init, tol=1e-7)
        error = np.linalg.norm(f - u.sum(axis=0)) / np.linalg.norm(f)
        assert error < 0.10, f"init={init} did not converge: error={error:.4f}"


class TestMCVMD:
    def test_output_shapes(self):
        f = _complex_signal(200)
        q, q_hat, omega_q = mcvmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        assert q.shape == (3, 200)
        assert q_hat.shape == (200, 3)
        assert omega_q.shape == (3,)

    def test_output_is_complex(self):
        f = _complex_signal()
        q, q_hat, _ = mcvmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        assert np.iscomplexobj(q)
        assert np.iscomplexobj(q_hat)

    def test_reconstruction(self):
        f = _complex_signal()
        q, _, _ = mcvmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        error = np.linalg.norm(f - q.sum(axis=0)) / np.linalg.norm(f)
        assert error < 0.10, f"Reconstruction error too high: {error:.4f}"

    def test_frequencies_recovered(self):
        """The three tones (+5, +20, +50 Hz) should be recovered as centre freqs."""
        f = _complex_signal()
        _, _, omega_q = mcvmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        expected = np.array([5, 20, 50]) / 1000.0
        assert np.allclose(np.sort(omega_q), expected, atol=1e-3), (
            f"Recovered frequencies {np.sort(omega_q)} != {expected}"
        )

    def test_real_input_rejected(self):
        with pytest.raises(TypeError, match="complex"):
            mcvmd(np.ones(100), alpha=2000, tau=0, K=2, DC=0, init=1, tol=1e-7)

    def test_1d_required(self):
        with pytest.raises(ValueError, match="1-D"):
            mcvmd(np.zeros((10, 2), dtype=complex), alpha=2000, tau=0, K=2, DC=0, init=1, tol=1e-7)

    def test_with_noise(self):
        np.random.seed(42)
        f = _complex_signal()
        f = f + 0.1 * (np.random.randn(len(f)) + 1j * np.random.randn(len(f)))
        q, _, _ = mcvmd(f, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
        error = np.linalg.norm(f - q.sum(axis=0)) / np.linalg.norm(f)
        assert error < 0.15, f"Noisy reconstruction error too high: {error:.4f}"
