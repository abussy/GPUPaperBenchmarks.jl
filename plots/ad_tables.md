# AD benchmark timings (unit: s)

Speedups in parentheses are relative to the 1 CPU thread result.

Band-gap tuning: BFGS optimization of the band gap of Cs$_2$InAgCl$_6$ (40 atoms, $E_{\mathrm{cut}} = 30$~Ha, $\Gamma$-point only, 6 SCF and 6 response solves). Response is the adjoint linear solve; SCF is the remainder.

| | SCF | Response | Total |
|:--|---:|---:|---:|
| CPU | 22,680 | 44,280 | 66,960 |
| CPU (threads) | 3,672 (6×) | 5,472 (8×) | 9,144 (7×) |
| AMDGPU | 273 (83×) | 287 (154×) | 560 (120×) |
| CUDA | 135 (168×) | 104 (426×) | 239 (280×) |

Lattice-parameter sensitivity: derivative of the equilibrium lattice constant of Cs$_2$InAgCl$_6$ with respect to the PBE parameters $\mu$ and $\beta$ (one SCF and one response solve). Response is the adjoint linear solve; SCF is the remainder.

| | SCF | Response | Total |
|:--|---:|---:|---:|
| CPU | 4,572 | 6,264 | 10,836 |
| CPU (threads) | 1,087 (4×) | 869 (7×) | 1,956 (6×) |
| AMDGPU | 305 (15×) | 124 (51×) | 429 (25×) |
| CUDA | 180 (25×) | 97 (65×) | 277 (39×) |
