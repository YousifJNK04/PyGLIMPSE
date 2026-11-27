"""Validate the four-factor FRET correction on synthetic ALEX data with known ground truth.

Simulates donor-only, acceptor-only and three doubly-labelled FRET populations with chosen
alpha (leakage), delta (direct excitation), gamma (detection) and beta (excitation) factors,
adds shot noise and background noise, then recovers all four factors with core.py and
compares them with the truth.

    python examples/synthetic_calibration.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import (compute_raw_ES, estimate_alpha_delta, partial_correct, estimate_gamma_beta,
                  bootstrap_gamma_beta, fully_correct)

TRUE = dict(alpha=0.07, delta=0.05, gamma=0.80, beta=1.20)
POPS = [("donor-only", None, 150), ("acceptor-only", None, 150),
        ("E=0.20", 0.20, 200), ("E=0.50", 0.50, 200), ("E=0.80", 0.80, 200)]
rng = np.random.default_rng(1)


def simulate():
    a, d, g, b = TRUE["alpha"], TRUE["delta"], TRUE["gamma"], TRUE["beta"]
    F = {k: [] for k in ("DD", "DA", "AA", "pop")}
    for i, (name, E, n) in enumerate(POPS):
        N = rng.lognormal(np.log(3000), 0.25, n)            # photons per molecule (heterogeneous brightness)
        if name == "donor-only":
            dd, fc, aa = N / g, np.zeros(n), np.zeros(n)
        elif name == "acceptor-only":
            dd, fc, aa = np.zeros(n), np.zeros(n), b * N
        else:
            dd, fc, aa = (1 - E) * N / g, E * N, b * N
        da = fc + a * dd + d * aa                            # crosstalk adds to the FRET channel
        noisy = [rng.poisson(np.maximum(x, 0)) + rng.normal(0, 30, n) for x in (dd, da, aa)]
        for k, x in zip(("DD", "DA", "AA"), noisy): F[k].append(x)
        F["pop"].append(np.full(n, i))
    return {k: np.concatenate(v) for k, v in F.items()}


F = simulate()
alpha, delta = estimate_alpha_delta(F["DD"], F["DA"], F["AA"])
Ep, Sp, _ = partial_correct(F["DD"], F["DA"], F["AA"], alpha, delta)
fret = F["pop"] >= 2
gamma, beta, info = estimate_gamma_beta(Ep[fret], Sp[fret])
g_ci, b_ci, g_sd, b_sd = bootstrap_gamma_beta(Ep[fret], Sp[fret], n_boot=1000)
est = dict(alpha=alpha, delta=delta, gamma=gamma, beta=beta)

print(f"{'factor':8s} {'true':>6s} {'recovered':>10s}")
for k in TRUE:
    extra = {"gamma": f"  95% CI [{g_ci[0]:.3f}, {g_ci[1]:.3f}]", "beta": f"  95% CI [{b_ci[0]:.3f}, {b_ci[1]:.3f}]"}.get(k, "")
    print(f"{k:8s} {TRUE[k]:6.3f} {est[k]:10.3f}{extra}")

E0, S0 = compute_raw_ES(F["DD"], F["DA"], F["AA"])
E1, S1, _ = fully_correct(F["DD"], F["DA"], F["AA"], alpha, delta, gamma, beta)
fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
cols = ["#7f8c8d", "#c0392b", "#2f7ed8", "#8e44ad", "#1aaf6c"]
for i, (name, E, _) in enumerate(POPS):
    m = F["pop"] == i
    ax[0].scatter(E0[m], S0[m], s=5, c=cols[i], alpha=.6, label=name)
    ax[1].scatter(E1[m], S1[m], s=5, c=cols[i], alpha=.6)
    if E is not None: ax[1].axvline(E, c=cols[i], lw=.8, ls="--")
ax[0].set_title("raw (apparent) E-S"); ax[1].set_title("after alpha, delta, gamma, beta correction")
for a_ in ax: a_.set_xlim(-0.1, 1.1); a_.set_ylim(-0.1, 1.15); a_.set_xlabel("E")
ax[0].set_ylabel("S"); ax[0].legend(fontsize=7, markerscale=3, loc="lower left")
fig.suptitle(f"Synthetic ALEX data: recovered gamma {gamma:.3f} (true {TRUE['gamma']}), beta {beta:.3f} (true {TRUE['beta']})", fontsize=10)
fig.tight_layout(); fig.savefig("synthetic_calibration.png", dpi=140)
print("saved synthetic_calibration.png (dashed lines = true E)")
