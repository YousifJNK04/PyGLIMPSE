"""Ground-truth tests for the smFRET correction pipeline (run: python -m pytest tests)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from core import estimate_alpha_delta, partial_correct, estimate_gamma_beta, fully_correct


def synth(alpha=0.07, delta=0.05, gamma=0.8, beta=1.2, seed=0):
    rng = np.random.default_rng(seed); out = {"DD": [], "DA": [], "AA": [], "E": []}
    for E, n in [("D", 150), ("A", 150), (0.2, 200), (0.5, 200), (0.8, 200)]:
        N = rng.lognormal(np.log(3000), 0.25, n)
        if E == "D": dd, fc, aa = N / gamma, 0 * N, 0 * N
        elif E == "A": dd, fc, aa = 0 * N, 0 * N, beta * N
        else: dd, fc, aa = (1 - E) * N / gamma, E * N, beta * N
        da = fc + alpha * dd + delta * aa
        for k, x in zip(("DD", "DA", "AA"), (dd, da, aa)): out[k].append(rng.poisson(x) + rng.normal(0, 30, n))
        out["E"].append(np.full(n, -1.0 if isinstance(E, str) else E))
    return {k: np.concatenate(v) for k, v in out.items()}


def test_recovers_all_four_factors():
    F = synth()
    a, d = estimate_alpha_delta(F["DD"], F["DA"], F["AA"])
    Ep, Sp, _ = partial_correct(F["DD"], F["DA"], F["AA"], a, d)
    m = F["E"] >= 0
    g, b, info = estimate_gamma_beta(Ep[m], Sp[m])
    assert abs(a - 0.07) < 0.01 and abs(d - 0.05) < 0.01
    assert abs(g - 0.8) < 0.03 and abs(b - 1.2) < 0.03


def test_corrected_E_matches_truth():
    F = synth(seed=3)
    a, d = estimate_alpha_delta(F["DD"], F["DA"], F["AA"])
    Ep, Sp, _ = partial_correct(F["DD"], F["DA"], F["AA"], a, d)
    m = F["E"] >= 0
    g, b, _ = estimate_gamma_beta(Ep[m], Sp[m])
    E, S, _ = fully_correct(F["DD"], F["DA"], F["AA"], a, d, g, b)
    for e in (0.2, 0.5, 0.8):
        sel = F["E"] == e
        assert abs(np.median(E[sel]) - e) < 0.02
        assert abs(np.median(S[sel]) - 0.5) < 0.03
