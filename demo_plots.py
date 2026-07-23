"""Visualise vmd / mcvmd decompositions of the test signals.

Runs the same three-tone signals used by ``test_mcvmd.py`` through ``vmd`` and
``mcvmd`` and writes two PNGs next to this script::

    python demo_plots.py

Requires matplotlib (a demo-only dependency, not needed to use the package).
"""

from __future__ import annotations

import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  # file output, no GUI needed
import matplotlib.pyplot as plt

from mcvmd import mcvmd, vmd

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA, TAU, K, DC, INIT, TOL = 2000, 0, 3, 0, 1, 1e-7


def plot_vmd():
    T = 1000
    t = np.linspace(0, 1, T, endpoint=False)
    f = (
        np.cos(2 * np.pi * 5 * t)
        + 0.5 * np.cos(2 * np.pi * 20 * t)
        + 0.3 * np.cos(2 * np.pi * 50 * t)
    )
    u, u_hat, omega = vmd(f, ALPHA, TAU, K, DC, INIT, TOL)
    recon = u.sum(axis=0)
    err = np.linalg.norm(f - recon) / np.linalg.norm(f)

    fig, axes = plt.subplots(K + 2, 1, figsize=(10, 9), sharex=False)
    fig.suptitle(f"vmd — real 3-tone signal (recon error {err:.2e})", fontsize=13)

    axes[0].plot(t, f, lw=0.8, color="0.3")
    axes[0].set_title("input signal")
    axes[1].plot(t, f, lw=1.5, color="0.7", label="input")
    axes[1].plot(t, recon, lw=0.8, color="C3", ls="--", label="Σ modes")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_title("reconstruction")

    for k in range(K):
        axes[k + 2].plot(t, u[k], lw=0.9, color=f"C{k}")
        axes[k + 2].set_title(f"mode {k}   (centre freq {omega[k]:.4f})")
    axes[-1].set_xlabel("time")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(HERE, "vmd_demo.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out, omega, err


def plot_mcvmd():
    T = 1000
    t = np.linspace(0, 1, T, endpoint=False)
    f = (
        np.exp(1j * 2 * np.pi * 5 * t)
        + 0.8 * np.exp(1j * 2 * np.pi * 20 * t)
        + 0.5 * np.exp(1j * 2 * np.pi * 50 * t)
    )
    q, q_hat, omega_q = mcvmd(f, ALPHA, TAU, K, DC, INIT, TOL)
    recon = q.sum(axis=0)
    err = np.linalg.norm(f - recon) / np.linalg.norm(f)
    tq = np.linspace(0, 1, q.shape[1], endpoint=False)
    freqs = np.fft.fftshift(np.fft.fftfreq(q.shape[1]))

    fig, axes = plt.subplots(K + 2, 2, figsize=(12, 9))
    fig.suptitle(f"mcvmd — complex 3-tone signal (recon error {err:.2e})", fontsize=13)

    # Left column: time domain (real & imag). Right column: spectra.
    axes[0, 0].plot(t, f.real, lw=0.8, color="0.3", label="Re")
    axes[0, 0].plot(t, f.imag, lw=0.8, color="C4", alpha=0.7, label="Im")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[0, 0].set_title("input signal (time)")

    axes[0, 1].plot(freqs, np.abs(np.fft.fftshift(np.fft.fft(f))), lw=0.8, color="0.3")
    axes[0, 1].set_title("input spectrum |F|")
    axes[0, 1].set_xlim(-0.1, 0.1)

    axes[1, 0].plot(t, f.real, lw=1.5, color="0.7", label="input Re")
    axes[1, 0].plot(tq, recon.real, lw=0.8, color="C3", ls="--", label="Σ modes Re")
    axes[1, 0].legend(loc="upper right", fontsize=8)
    axes[1, 0].set_title("reconstruction (Re)")
    axes[1, 1].axis("off")

    for k in range(K):
        axes[k + 2, 0].plot(tq, q[k].real, lw=0.9, color=f"C{k}", label="Re")
        axes[k + 2, 0].plot(tq, q[k].imag, lw=0.9, color=f"C{k}", ls=":", alpha=0.7, label="Im")
        axes[k + 2, 0].legend(loc="upper right", fontsize=7)
        axes[k + 2, 0].set_title(f"mode {k} (time)")

        axes[k + 2, 1].plot(freqs, np.abs(q_hat[:, k]), lw=0.9, color=f"C{k}")
        axes[k + 2, 1].axvline(omega_q[k], color="k", ls="--", lw=0.8)
        axes[k + 2, 1].set_title(f"mode {k} spectrum — centre {omega_q[k]:+.4f}")
        axes[k + 2, 1].set_xlim(-0.1, 0.1)

    axes[-1, 0].set_xlabel("time")
    axes[-1, 1].set_xlabel("normalised frequency")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(HERE, "mcvmd_demo.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out, omega_q, err


if __name__ == "__main__":
    p1, om1, e1 = plot_vmd()
    print(f"vmd   -> {p1}\n        centre freqs {np.round(om1, 4)}  recon err {e1:.2e}")
    p2, om2, e2 = plot_mcvmd()
    print(f"mcvmd -> {p2}\n        centre freqs {np.round(om2, 4)}  recon err {e2:.2e}")
