# mcvmdpy.py

MCVMD: Modified Complex Variational Mode Decomposition.

Variational Mode Decomposition (VMD) for real-valued signals, and its complex
extension (MCVMD, after Miao et al., 2022) for complex-valued signals.

## Layout

Everything lives in one folder — a single core module plus its tests:

```
mcvmdpy.py/mcvmd/
    mcvmd.py         # vmd() and mcvmd(), pure NumPy
    test_mcvmd.py    # pytest suite for both
    demo_plots.py    # optional: renders vmd_demo.png / mcvmd_demo.png
```

`mcvmdpy.py/mcvmdpy.py` is the original single-file reference implementation,
kept for provenance.

## Usage

```python
from mcvmd import vmd, mcvmd

# Real-valued signal
u, u_hat, omega = vmd(signal, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)

# Complex-valued signal
q, q_hat, omega_q = mcvmd(signal, alpha=2000, tau=0, K=3, DC=0, init=1, tol=1e-7)
```

Only NumPy is required at runtime; `pytest` is needed to run the tests.

```
cd mcvmdpy.py/mcvmd
pytest
```

To regenerate the decomposition plots (requires `matplotlib`, demo-only):

```
cd mcvmdpy.py/mcvmd
python demo_plots.py    # writes vmd_demo.png and mcvmd_demo.png
```

## Notes

- The previous version was split across five modules (`__init__`, `_core`,
  `_mcvmd`, `_numba_kernels`, `py.typed`) and depended on **Numba** and
  **SciPy**. It could not import at all without SciPy installed. It has been
  consolidated into one pure-NumPy module with identical numerical output
  (verified to machine precision against the previous implementation).
- **Fixed bug:** the previous `mcvmd` computed centre frequencies over an array
  sized `len(q) * 2` — but `q` has shape `(K, N)`, so `len(q)` was the mode
  count `K`, not the mode length `N`, making the returned `omega_q` meaningless.
  It now uses a full-spectrum centroid over each complex mode, which recovers
  the true centre frequencies (verified against a synthetic signal with tones
  at 5, 20 and 50 Hz).

## References

- K. Dragomiretskiy and D. Zosso, "Variational Mode Decomposition," *IEEE Trans.
  Signal Process.*, 62(3), 531–544, 2014.
- Q. Miao et al., "A Modified Complex Variational Mode Decomposition Method for
  Analyzing Nonstationary Signals with the Low-Frequency Trend," *Sensors*,
  22(5), 1801, 2022. https://doi.org/10.3390/s22051801
- Real-valued VMD based on [PyVMD](https://github.com/vrcarva/vmdpy) by
  Vinícius Rezende Carvalho.
