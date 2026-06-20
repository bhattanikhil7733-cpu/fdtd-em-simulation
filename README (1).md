# ECE 4040 — FDTD Electromagnetic Simulation

Final project for **ECE 4040: Electromagnetic Simulation** (Special Topics), University of Idaho, Spring 2026.

**Student:** Nikhil Bhatt — bhat9317@vandals.uidaho.edu  
**Instructor:** Dr. Ata Zadehgol

---

## Overview

Eight Finite-Difference Time-Domain (FDTD) simulation problems spanning five orders of magnitude in frequency — from microwave X-band (8–12 GHz) to optical telecom (192 THz).

All simulations use the **Yee FDTD algorithm** on uniform Cartesian grids with:
- Spatial resolution: Δℓ ≤ λ_min / 20
- Time step: CFL stability condition (Δt = 0.99 Δℓ/c)

---

## Problems

### Part I — PEC Waveguides (X-Band, 8–12 GHz)
| Problem | Description |
|---|---|
| 1 | 1D wave propagation and PEC reflection — standing wave, Mur ABC |
| 2 | 2D TEz mode cutoff in a parallel-plate waveguide (fc = 9 GHz) |
| 3 | X-band waveguide iris — S-parameter extraction (S11, S21) |

### Part II — SOI Photonics (192 THz / 1.55 μm)
| Problem | Description |
|---|---|
| 4 | 1D Fresnel reflection at vacuum-silicon interface (nSi = 3.48) |
| 5 | 2D SOI slab waveguide mode propagation (220 nm Si core) |
| 6 | SOI waveguide micro-bend radiation loss (90° bend) |

### Part III — Aperture Antennas
| Problem | Description |
|---|---|
| 7 | 2D PEC slit aperture radiation with UPML boundaries |
| 8 | 2D H-plane flared horn antenna — far-field pattern and aperture phase |

---

## Repository Structure

```
fdtd-em-simulation/
├── ECE4040_simulation.py   # Main FDTD simulation code (all 8 problems)
├── run_all.py              # Runner script — executes all problems sequentially
├── report.tex              # LaTeX source for the final report
├── report.pdf              # Compiled final report
├── figures/                # All generated figures (PNG)
│   ├── p1_*.png
│   ├── p2_*.png
│   ├── ...
│   └── p8_*.png
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/bhattanikhil7733-cpu/fdtd-em-simulation
cd fdtd-em-simulation
pip install numpy matplotlib scipy
python run_all.py
```

Figures are saved to the `figures/` directory. To run a single problem:

```python
from ECE4040_simulation import problem1, problem2  # etc.
problem1()
```

---

## Key Results

- **Problem 1:** PEC reflection confirmed — 180° phase reversal, λ/2 node spacing in standing wave
- **Problem 2:** TE1 cutoff at 9 GHz verified; simulated phase velocity matches analytical to <1% error
- **Problem 3:** Iris S-parameters extracted; power conservation |S11|² + |S21|² ≤ 1 verified
- **Problem 4:** Fresnel R ≈ 0.307, T ≈ 0.693 — matches analytical values
- **Problem 5:** Guided mode confined in 220 nm Si core; Poynting vector shows evanescent tails
- **Problem 6:** Bend radiation leakage visualised; centrifugal field shift confirmed
- **Problem 7:** Sub-wavelength slit → near-omnidirectional pattern (Huygens' principle); UPML absorption verified
- **Problem 8:** Horn narrows beam vs. slit; quadratic aperture phase error δφ ∝ y² confirmed

---

## Dependencies

- Python 3.9+
- numpy
- matplotlib
- scipy

---

## References

1. A. Zadehgol, "Complex s-Plane Modeling and 2D Characterization of the Stochastic Scattering Loss in Symmetric Dielectric Slab Waveguides," *IEEE Access*, vol. 9, 2021.
2. A. Zadehgol, "Deterministic Reduced Order Macro Models for Computing the Broad-Band Radiation Field Pattern of Antenna Arrays in FDTD," *IEEE TAP*, vol. 64, no. 6, 2016.
3. A. Zadehgol, "Stochastic Reduced-Order Electromagnetic Macro-Models in FDTD," *IEEE TAP*, vol. 64, no. 8, 2016.

---

## License

MIT
