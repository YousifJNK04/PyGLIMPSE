"""
core.py - PyGLIMPSE
All the actual analysis code. No GUI stuff, so you can import
this from scripts/notebooks too.
"""

import json
import os
from dataclasses import dataclass
import numpy as np
import tifffile
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.optimize import curve_fit
from skimage.feature import peak_local_max
from skimage.morphology import white_tophat, disk
from skimage.measure import ransac
from skimage.transform import AffineTransform


# --- CAMERA MODEL ---

@dataclass
class CameraModel:
    """EMCCD camera parameters for ADU -> photon conversion.

    Matches the MATLAB ADU_to_photon.m formula:
        photons = (adu_sum - offset * n_pixels) * preamp / em_gain / qe

    Default values match the lab acquisition settings used in
    TrajAnalyzeme.m / ADU_to_photon.m.

    Attributes
    ----------
    offset : float
        Camera read-noise offset (ADU). Subtracted as offset * n_pixels.
    preamp : float
        Pre-amplification factor applied before EM gain.
    em_gain : int or float
        EM gain used during acquisition.
    qe : float
        Quantum efficiency of the detector at the imaging wavelength.
    """
    offset: float = 100.0
    preamp: float = 2.4
    em_gain: float = 500.0
    qe: float = 0.9

    def adu_to_photons(self, adu_sum: float, n_pixels: int) -> float:
        """Convert background-subtracted ADU sum to detected photons.

        Parameters
        ----------
        adu_sum : float
            Total ADU counts summed over the aperture (or over multiple frames).
            Units: ADU.
        n_pixels : int
            Number of pixels contributing to adu_sum (aperture area, optionally
            multiplied by number of frames when summing over time).

        Returns
        -------
        float
            Estimated number of detected photons. Units: photons.
        """
        return (adu_sum - self.offset * n_pixels) * self.preamp / self.em_gain / self.qe

    @property
    def adu_per_photon_effective(self) -> float:
        """Effective ADU counts per detected photon (legacy compatibility).

        Derived from the camera model as em_gain * qe / preamp.
        Equivalent to the ``adu_per_photon`` scalar used in older code.
        Units: ADU/photon.
        """
        return self.em_gain * self.qe / self.preamp


def read_emccd_calibration(fits_path, qe=0.9):
    """Extract EMCCD acquisition calibration from an Andor Solis FITS header.

    Andor writes the *actual* camera settings into the FITS header, so when a
    .fits sits next to a .tif we can recover the true ADU->photon conversion
    instead of relying on hardcoded defaults. The key fields are:

      GAIN     - EM gain used during acquisition.
      SNTVTY   - sensitivity in electrons per ADU (the conventional-amplifier
                 e-/ADU for the preamp/readout setting actually used). This is
                 the value that belongs in the ``preamp`` slot of the photon
                 conversion; the lab default of 2.4 only matches one specific
                 preamp setting and silently under-counts on others.
      KCT/ACT  - kinetic / accumulate cycle time (s) -> frame rate.
      EXPOSURE - exposure time (s), used as a fallback for cycle time.
      DTNWLGTH - detection wavelength (nm).

    Parameters
    ----------
    fits_path : str
        Path to the FITS file.
    qe : float
        Quantum efficiency to fold into ``adu_per_photon``.

    Returns
    -------
    dict
        Any of ``em_gain``, ``sensitivity`` (e-/ADU), ``adu_per_photon``,
        ``fps``, ``wavelength_nm``. Missing/unparseable fields are omitted.
    """
    from fitsio_min import read_fits_header
    hdr = read_fits_header(fits_path)

    def fnum(key):
        try:
            return float(hdr[key])
        except (KeyError, ValueError, TypeError):
            return None

    out = {}
    g = fnum("GAIN")
    s = fnum("SNTVTY")
    if g is not None:
        out["em_gain"] = g
    if s is not None and s > 0:
        out["sensitivity"] = s
    if g is not None and s is not None and s > 0:
        # ADU/photon = em_gain * qe / sensitivity  (inverse of adu_to_photons)
        out["adu_per_photon"] = g * qe / s
    cycle = fnum("KCT") or fnum("ACT") or fnum("EXPOSURE")
    if cycle and cycle > 0:
        out["fps"] = 1.0 / cycle
    w = fnum("DTNWLGTH")
    if w:
        out["wavelength_nm"] = w
    return out


# --- I/O ---

def load_tiff(path):
    """Load TIFF stack -> float32 (frames, y, x)."""
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D TIFF, got shape {arr.shape}")
    return arr.astype(np.float32)


def load_fits(path):
    """Load a FITS image cube -> float32 (frames, y, x).

    Minimal reader (no astropy): handles a single primary HDU with
    BITPIX 8/16/32/-32/-64 and applies BZERO/BSCALE. A 2D image
    (no NAXIS3) is promoted to a single-frame stack.
    """
    hdr = {}
    with open(path, "rb") as f:
        data_offset = 0
        while True:
            block = f.read(2880)
            if not block:
                break
            data_offset += 2880
            end = False
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("latin1")
                key = card[:8].strip()
                if key == "END":
                    end = True
                    break
                if card[8:10] == "= ":
                    val = card[10:].split("/")[0].strip().strip("'").strip()
                    hdr[key] = val
            if end:
                break
        bitpix = int(hdr["BITPIX"])
        n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        n3 = int(hdr.get("NAXIS3", 1))
        bzero = float(hdr.get("BZERO", 0))
        bscale = float(hdr.get("BSCALE", 1))
        dtype = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[bitpix]
        count = n1 * n2 * n3
        f.seek(data_offset)
        raw = np.frombuffer(f.read(count * abs(bitpix) // 8),
                            dtype=dtype, count=count)
    arr = raw.astype(np.float32)
    if bscale != 1 or bzero != 0:
        arr = arr * bscale + bzero
    return arr.reshape(n3, n2, n1)


def load_image(path):
    """Load a TIFF or FITS image stack -> float32 (frames, y, x).

    Dispatches on file extension so callers can accept either format.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".fits", ".fit", ".fts"):
        return load_fits(path)
    return load_tiff(path)


def safe_mean_frames(stack, start, end):
    n = stack.shape[0]
    start, end = int(start), int(end)
    if start < 0 or end > n or start >= end:
        raise ValueError(f"Invalid slice [{start}:{end}) for {n} frames")
    return stack[start:end].mean(axis=0)


def mean_over_ranges(stack, ranges):
    imgs = [safe_mean_frames(stack, s, e) for s, e in ranges if e > s]
    if not imgs:
        raise ValueError("No valid frame ranges")
    return np.mean(np.stack(imgs), axis=0)


# --- SPOT DETECTION ---

def detect_spots(img, sigma=1.2, k=1.6, threshold_sigma=3.5,
                 min_distance=4, tophat_radius=None):
    """
    Difference-of-Gaussians spot detection with sub-pixel refinement.

    Returns Nx2 array of (x, y) centres.
    """
    img = img.astype(np.float32)
    if tophat_radius:
        img = img - np.percentile(img, 5)
        img = np.clip(img, 0, None)
        filtered = white_tophat(img, disk(tophat_radius))
    else:
        g1 = gaussian_filter(img, sigma)
        g2 = gaussian_filter(img, sigma * k)
        filtered = g1 - g2
        filtered = np.clip(filtered, 0, None)

    # Threshold
    bg = filtered[filtered < np.percentile(filtered, 95)]
    if len(bg) > 0:
        mu, sig = np.mean(bg), np.std(bg)
        thresh = mu + threshold_sigma * sig
    else:
        thresh = np.percentile(filtered, 99)

    coords = peak_local_max(filtered, min_distance=min_distance,
                            threshold_abs=thresh)
    if len(coords) == 0:
        return np.empty((0, 2), dtype=float), filtered

    # Sub-pixel centroid refinement (intensity-weighted within 2px window)
    h, w = img.shape
    xy = np.zeros((len(coords), 2), dtype=float)
    for i, (row, col) in enumerate(coords):
        r = 2
        y0, y1 = max(0, row - r), min(h, row + r + 1)
        x0, x1 = max(0, col - r), min(w, col + r + 1)
        patch = filtered[y0:y1, x0:x1]
        patch = np.clip(patch, 0, None)
        total = patch.sum()
        if total > 0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            xy[i, 0] = np.sum(xx * patch) / total  # sub-pixel x
            xy[i, 1] = np.sum(yy * patch) / total  # sub-pixel y
        else:
            xy[i, 0] = col
            xy[i, 1] = row
    return xy, filtered


def detect_spots_simple(img, threshold_rel=0.05, min_distance=4,
                        tophat_radius=7):
    """Simpler detection using top-hat + relative threshold."""
    img = img.astype(np.float32)
    img -= np.percentile(img, 5)
    img = np.clip(img, 0, None)
    proc = white_tophat(img, disk(tophat_radius))
    coords = peak_local_max(proc, min_distance=min_distance,
                            threshold_rel=threshold_rel)
    if len(coords) == 0:
        return np.empty((0, 2), dtype=float)
    # Sub-pixel centroid refinement
    h, w = img.shape
    xy = np.zeros((len(coords), 2), dtype=float)
    for i, (row, col) in enumerate(coords):
        r = 2
        y0, y1 = max(0, row - r), min(h, row + r + 1)
        x0, x1 = max(0, col - r), min(w, col + r + 1)
        patch = proc[y0:y1, x0:x1]
        patch = np.clip(patch, 0, None)
        total = patch.sum()
        if total > 0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            xy[i, 0] = np.sum(xx * patch) / total
            xy[i, 1] = np.sum(yy * patch) / total
        else:
            xy[i, 0] = col
            xy[i, 1] = row
    return xy


def compute_snr(img, xy, r_signal=2, r_bg_in=3, r_bg_out=5):
    """Compute SNR for each spot."""
    h, w = img.shape
    snrs = []
    for x, y in xy:
        margin = r_bg_out + 1
        y0, y1 = max(0, int(y)-margin), min(h, int(y)+margin+1)
        x0, x1 = max(0, int(x)-margin), min(w, int(x)+margin+1)
        patch = img[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr2 = (xx - x)**2 + (yy - y)**2
        sig_mask = rr2 <= r_signal**2
        bg_mask = (rr2 >= r_bg_in**2) & (rr2 <= r_bg_out**2)
        if sig_mask.sum() == 0 or bg_mask.sum() < 5:
            snrs.append(np.nan)
            continue
        signal = np.mean(patch[sig_mask])
        bg_mean = np.mean(patch[bg_mask])
        bg_std = np.std(patch[bg_mask])
        snrs.append((signal - bg_mean) / max(bg_std, 1e-9))
    return np.array(snrs)


# --- APERTURE PHOTOMETRY ---

def aperture_intensity(img, x, y, r=3, bg_inner=4, bg_outer=6):
    """Background-subtracted aperture sum at (x, y).

    Default aperture r=3 px captures the PSF wings that a tight r=2 aperture
    discards (~1.4x more flux for our EMCCD PSF); the background annulus is
    pushed out to 4-6 px to stay off those wings without hitting neighbours.
    """
    h, w = img.shape
    margin = bg_outer + 1
    y0, y1 = max(0, int(y)-margin), min(h, int(y)+margin+1)
    x0, x1 = max(0, int(x)-margin), min(w, int(x)+margin+1)
    patch = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr2 = (xx - x)**2 + (yy - y)**2
    spot = rr2 <= r*r
    bg = (rr2 >= bg_inner**2) & (rr2 <= bg_outer**2)
    if spot.sum() == 0 or bg.sum() < 5:
        return np.nan
    return float(np.sum(patch[spot] - np.median(patch[bg])))


def extract_trace(stack, x, y, r=3, bg_inner=4, bg_outer=6):
    """Extract intensity trace for one molecule across all frames."""
    trace = np.zeros(stack.shape[0])
    for f in range(stack.shape[0]):
        trace[f] = aperture_intensity(stack[f], x, y, r, bg_inner, bg_outer)
    return trace


# --- CHANNEL REGISTRATION ---

def nn_pairs_onetoone(src_xy, dst_xy, cutoff):
    """Nearest-neighbour matching with one-to-one enforcement."""
    if len(src_xy) == 0 or len(dst_xy) == 0:
        return np.empty((0, 2), int), np.array([])
    tree = cKDTree(dst_xy)
    d, j = tree.query(src_xy, distance_upper_bound=cutoff)
    valid = np.isfinite(d) & (d < cutoff) & (j < len(dst_xy))
    idx_src = np.where(valid)[0]
    idx_dst = j[valid]
    dists = d[valid]
    best = {}
    for s, t, dist in zip(idx_src, idx_dst, dists):
        if t not in best or dist < best[t][1]:
            best[t] = (s, dist)
    pairs = np.array([[s, t] for t, (s, _) in best.items()], dtype=int)
    pair_dists = np.array([dist for _, (_, dist) in best.items()])
    return pairs, pair_dists


def register_beads(don_xy, acc_xy, cutoff=8.0):
    """
    Register two bead point clouds. Returns AffineTransform
    (donor -> acceptor mapping) and diagnostics dict.
    """
    if len(don_xy) < 3 or len(acc_xy) < 3:
        return AffineTransform(), {
            "method": "identity", "n_beads": 0,
            "residuals": np.array([]), "median_residual": np.inf,
            "trustworthy": False}

    # Try direct NN first (channels may already be ~aligned)
    best_shift, best_n, best_resid = None, 0, None
    for sc in [cutoff, cutoff*1.5, cutoff*2]:
        pairs, _ = nn_pairs_onetoone(don_xy, acc_xy, cutoff=sc)
        if len(pairs) >= 3:
            disps = acc_xy[pairs[:, 1]] - don_xy[pairs[:, 0]]
            shift = np.median(disps, axis=0)
            moved = don_xy + shift
            p2, d2 = nn_pairs_onetoone(moved, acc_xy, cutoff=cutoff)
            if len(p2) > best_n:
                best_shift, best_n, best_resid = shift, len(p2), d2
            break

    # Centroid fallback
    pre_shift = np.median(acc_xy, axis=0) - np.median(don_xy, axis=0)
    src_pre = don_xy + pre_shift
    pc, dc = nn_pairs_onetoone(src_pre, acc_xy, cutoff=cutoff)
    if len(pc) >= 3:
        disps = acc_xy[pc[:, 1]] - don_xy[pc[:, 0]]
        shift_c = np.median(disps, axis=0)
        moved_c = don_xy + shift_c
        p3, d3 = nn_pairs_onetoone(moved_c, acc_xy, cutoff=cutoff)
        if len(p3) > best_n:
            best_shift, best_n, best_resid = shift_c, len(p3), d3

    if best_shift is None:
        best_shift = pre_shift
        moved = don_xy + pre_shift
        _, best_resid = nn_pairs_onetoone(moved, acc_xy, cutoff=cutoff*2)
        best_n = 0

    model = AffineTransform(translation=best_shift)
    med = float(np.median(best_resid)) if len(best_resid) > 0 else np.inf
    trust = best_n >= 3 and med < 3.0

    # Try RANSAC affine if enough beads
    if best_n >= 8:
        try:
            pairs_all, _ = nn_pairs_onetoone(don_xy + best_shift, acc_xy,
                                              cutoff=cutoff)
            if len(pairs_all) >= 6:
                src = don_xy[pairs_all[:, 0]]
                dst = acc_xy[pairs_all[:, 1]]
                model_r, inliers = ransac((src, dst), AffineTransform,
                                          min_samples=3, residual_threshold=2.0,
                                          max_trials=1000)
                if inliers is not None and inliers.sum() >= 6:
                    pred = model_r(src[inliers])
                    resid_a = np.sqrt(((pred - dst[inliers])**2).sum(axis=1))
                    if np.median(resid_a) < med * 0.8:
                        model = model_r
                        best_resid = resid_a
                        best_n = int(inliers.sum())
                        med = float(np.median(resid_a))
                        trust = True
        except Exception:
            pass

    return model, {
        "method": "translation" if np.allclose(model.params[:2, :2],
                                                np.eye(2), atol=0.01) else "affine",
        "n_beads": best_n,
        "residuals": best_resid if best_resid is not None else np.array([]),
        "median_residual": med,
        "trustworthy": trust,
        "matrix": model.params.tolist(),
    }


def register_per_sample(src_xy, dst_xy, cutoff=5.0):
    """Per-sample FDD->FDA translation from spot matching."""
    if len(src_xy) < 3 or len(dst_xy) < 3:
        return AffineTransform(), 0
    shift = np.median(dst_xy, axis=0) - np.median(src_xy, axis=0)
    moved = src_xy + shift
    p0, _ = nn_pairs_onetoone(moved, dst_xy, cutoff=cutoff*2)
    if len(p0) >= 3:
        disps = dst_xy[p0[:, 1]] - src_xy[p0[:, 0]]
        shift = np.median(disps, axis=0)
    model = AffineTransform(translation=shift)
    moved2 = src_xy + shift
    p2, _ = nn_pairs_onetoone(moved2, dst_xy, cutoff=cutoff)
    return model, len(p2)


# --- PROBABILISTIC COLOCALIZATION ---

def colocalize_bayesian(src_xy, dst_xy, transform, shape,
                        sigma_coloc=1.0, prior=0.5, cutoff=5.0,
                        n_random=500):
    """Bayesian colocalization scoring.
    P(coloc|r) vs P(random|r) using Rayleigh likelihood and order-stats
    corrected Poisson NN for the null. Returns pairs, scores, distances, etc."""
    src_t = transform(src_xy) if len(src_xy) > 0 else src_xy.copy()
    pairs, dists = nn_pairs_onetoone(src_t, dst_xy, cutoff=cutoff)

    h, w = shape
    A = h * w
    N_dst = len(dst_xy)
    rho = N_dst / A  # density

    # Compute Bayesian score for each pair
    scores = np.zeros(len(pairs))
    for i, (_, _) in enumerate(pairs):
        r = dists[i]
        # P(r | coloc): Rayleigh
        p_coloc = (r / sigma_coloc**2) * np.exp(-r**2 / (2 * sigma_coloc**2))
        # P(r | random): order-statistics corrected Poisson NN
        F_r = 1 - np.exp(-rho * np.pi * r**2)
        # PDF of order-statistics minimum
        f_r = 2 * np.pi * rho * r * np.exp(-rho * np.pi * r**2)
        p_random = N_dst * f_r * (1 - F_r)**(N_dst - 1) if N_dst > 0 else 1e-9
        p_random = max(p_random, 1e-12)
        p_coloc = max(p_coloc, 1e-12)
        # Posterior
        scores[i] = (p_coloc * prior) / (p_coloc * prior + p_random * (1 - prior))

    # Monte Carlo chance fraction
    if len(src_xy) > 0 and len(dst_xy) > 0:
        rng = np.random.default_rng(0)
        tree = cKDTree(dst_xy)
        n_src = len(src_xy)
        counts = []
        for _ in range(n_random):
            rand = np.column_stack([rng.uniform(0, w, n_src),
                                    rng.uniform(0, h, n_src)])
            d, j = tree.query(rand, distance_upper_bound=cutoff)
            counts.append(np.sum(np.isfinite(d) & (d < cutoff)))
        chance_frac = float(np.mean(counts) / max(n_src, 1))
    else:
        chance_frac = 0.0

    obs_frac = len(pairs) / max(len(src_xy), 1)

    return {
        "pairs": pairs,
        "distances": dists,
        "scores": scores,
        "src_transformed": src_t,
        "observed_n": len(pairs),
        "observed_fraction": obs_frac,
        "chance_fraction": chance_frac,
        "enrichment": obs_frac / max(chance_frac, 1e-6),
        "n_high_confidence": int(np.sum(scores > 0.5)),
    }


# --- FRET CORRECTIONS (Hellenkamp 2018 / Lee 2005) ---

def compute_raw_ES(F_DD, F_DA, F_AA):
    """Raw apparent E and S."""
    denom_E = F_DD + F_DA
    denom_S = F_DD + F_DA + F_AA
    good = (denom_E > 0) & (denom_S > 0)
    E = np.full(len(F_DD), np.nan)
    S = np.full(len(F_DD), np.nan)
    E[good] = F_DA[good] / denom_E[good]
    S[good] = denom_E[good] / denom_S[good]
    return E, S


def compute_perframe_ES(don_stack, acc_stack, pairs, spots_don, spots_acc,
                        dd_range, aa_ranges, r=2, bg_in=3, bg_out=5):
    """
    Compute E and S per frame per molecule for dense E-S histograms.

    Returns (E_all, S_all) - 1D arrays with one entry per frame per molecule.
    Typically len = n_molecules x n_DD_frames.
    """
    dd_s, dd_e = dd_range
    E_all, S_all = [], []

    # Precompute mean AA image for F_AA per molecule
    FAA_img = mean_over_ranges(acc_stack, aa_ranges)

    for i_src, i_dst in pairs:
        xd, yd = spots_don[i_src]
        xa, ya = spots_acc[i_dst]

        # F_AA is constant (mean over AA block)
        faa = aperture_intensity(FAA_img, xa, ya, r, bg_in, bg_out)
        if not np.isfinite(faa) or faa <= 0:
            continue

        # Per-frame DD and DA
        for f in range(dd_s, dd_e):
            fdd = aperture_intensity(don_stack[f], xd, yd, r, bg_in, bg_out)
            fda = aperture_intensity(acc_stack[f], xa, ya, r, bg_in, bg_out)
            if not (np.isfinite(fdd) and np.isfinite(fda)):
                continue
            denom_e = fdd + fda
            denom_s = fdd + fda + faa
            if denom_e > 0 and denom_s > 0:
                E_all.append(fda / denom_e)
                S_all.append(denom_e / denom_s)

    return np.array(E_all), np.array(S_all)


def estimate_alpha_delta(F_DD, F_DA, F_AA):
    """Estimate alpha (donor leakage) and delta (direct excitation)."""
    E, S = compute_raw_ES(F_DD, F_DA, F_AA)
    finite = np.isfinite(E) & np.isfinite(S)

    # Donor-only: high S, low E -> alpha
    do = finite & (S > 0.8) & (E < 0.2)
    if do.sum() >= 3:
        alpha = float(np.median(F_DA[do] / np.clip(F_DD[do], 1e-9, None)))
    else:
        thr = np.nanpercentile(S[finite], 85) if finite.sum() > 0 else 0.8
        do2 = finite & (S >= thr)
        alpha = float(np.median(F_DA[do2] / np.clip(F_DD[do2], 1e-9, None))) \
            if do2.sum() >= 3 else 0.0

    # Acceptor-only: low S -> delta
    ao = finite & (S < 0.2) & (E > 0.8)
    if ao.sum() >= 3:
        delta = float(np.median(F_DA[ao] / np.clip(F_AA[ao], 1e-9, None)))
    else:
        thr = np.nanpercentile(S[finite], 15) if finite.sum() > 0 else 0.2
        ao2 = finite & (S <= thr)
        delta = float(np.median(F_DA[ao2] / np.clip(F_AA[ao2], 1e-9, None))) \
            if ao2.sum() >= 3 else 0.0

    return max(alpha, 0.0), max(delta, 0.0)


def partial_correct(F_DD, F_DA, F_AA, alpha, delta):
    """Apply alpha/delta correction -> E_partial, S_partial."""
    Fc = F_DA - alpha * F_DD - delta * F_AA
    Fc = np.maximum(Fc, 1e-9)
    Ep = Fc / (F_DD + Fc)
    Sp = (F_DD + Fc) / (F_DD + Fc + F_AA)
    return Ep, Sp, Fc


def estimate_gamma_beta(Ep, Sp):
    """gamma and beta from 1/S vs E linear fit (Lee 2005 / Hellenkamp 2018).
    1/S = slope*E + intercept, then beta = intercept + slope - 1, gamma = (intercept-1)/beta.
    Do NOT use gamma = 1/(1+slope), that gives wrong beta."""
    good = ((Sp > 0.15) & (Sp < 0.95) &
            (Ep > 0.05) & (Ep < 0.95) &
            np.isfinite(Ep) & np.isfinite(Sp))
    Eg, Sg = Ep[good], Sp[good]
    if len(Eg) < 5:
        return 1.0, 1.0, {"n_fret": len(Eg), "r_squared": 0, "method": "fallback"}

    inv_S = 1.0 / Sg
    coeffs = np.polyfit(Eg, inv_S, 1)
    slope, intercept = coeffs

    # Lee 2005 / Hellenkamp 2018
    beta = float(intercept + slope - 1.0)
    gamma = float((intercept - 1.0) / beta) if abs(beta) > 1e-6 else 1.0

    gamma = float(np.clip(gamma, 0.1, 20.0))
    beta = float(np.clip(beta, 0.01, 100.0))

    pred = slope * Eg + intercept
    ss_res = np.sum((inv_S - pred)**2)
    ss_tot = np.sum((inv_S - np.mean(inv_S))**2)
    r2 = 1 - ss_res / max(ss_tot, 1e-12)

    return gamma, beta, {
        "slope": float(slope), "intercept": float(intercept),
        "r_squared": float(r2), "n_fret": int(len(Eg)),
        "method": "1/S_vs_E_linear_fit"}


def fully_correct(F_DD, F_DA, F_AA, alpha, delta, gamma, beta):
    """Full four-factor correction -> E_corr, S_corr."""
    Fc = np.maximum(F_DA - alpha * F_DD - delta * F_AA, 1e-9)
    E = Fc / (gamma * F_DD + Fc)
    S = (gamma * F_DD + Fc) / (gamma * F_DD + Fc + F_AA / beta)
    return E, S, Fc


def bootstrap_gamma_beta(Ep, Sp, n_boot=2000, seed=42):
    """Bootstrap CIs for gamma and beta. Returns (gamma_ci, beta_ci, gamma_std, beta_std)."""
    rng = np.random.default_rng(seed)
    n = len(Ep)
    if n < 10:
        return (np.nan, np.nan), (np.nan, np.nan), np.nan, np.nan
    gammas, betas = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        g, b, info = estimate_gamma_beta(Ep[idx], Sp[idx])
        if info["method"] != "fallback" and 0.1 < g < 20 and 0.01 < b < 100:
            gammas.append(g)
            betas.append(b)
    if len(gammas) < 50:
        return (np.nan, np.nan), (np.nan, np.nan), np.nan, np.nan
    gammas = np.array(gammas)
    betas = np.array(betas)
    return (tuple(np.percentile(gammas, [2.5, 97.5])),
            tuple(np.percentile(betas, [2.5, 97.5])),
            float(np.std(gammas)),
            float(np.std(betas)))


# --- STATISTICAL UTILITIES ---

def bootstrap_median_ci(data, n_boot=5000, ci=95, seed=42):
    """Bootstrap 95% CI on the median."""
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 3:
        m = float(np.median(data)) if len(data) else np.nan
        return m, np.nan, np.nan
    rng = np.random.default_rng(seed)
    n = len(data)
    medians = np.array([np.median(rng.choice(data, n, replace=True))
                        for _ in range(n_boot)])
    alpha = (100 - ci) / 2
    lo, hi = np.percentile(medians, [alpha, 100 - alpha])
    return float(np.median(data)), float(lo), float(hi)


def fit_bleach_exponential(bleach_times_s):
    """Fit monoexponential to bleach time distribution.
    Fits log(survival) = -t/tau. Returns dict with tau, tau_err, etc. or None."""
    times = np.asarray(bleach_times_s, dtype=float)
    times = times[np.isfinite(times) & (times > 0)]
    if len(times) < 5:
        return None

    # Sort times and build empirical survival curve
    t_sorted = np.sort(times)
    n = len(t_sorted)
    # Survival fraction: 1 - CDF
    survival = 1.0 - np.arange(1, n + 1) / n

    # Avoid log(0)
    valid = survival > 0
    t_fit = t_sorted[valid]
    s_fit = survival[valid]

    # Linear fit to log(survival) = -t/tau
    try:
        log_s = np.log(s_fit)
        coeffs, cov = np.polyfit(t_fit, log_s, 1, cov=True)
        slope = coeffs[0]  # = -1/tau
        if slope >= 0:
            return None
        tau = -1.0 / slope
        # Propagate uncertainty: d(tau)/d(slope) = 1/slope^2
        slope_err = np.sqrt(cov[0, 0])
        tau_err = slope_err / (slope ** 2)

        # Goodness of fit
        pred = coeffs[0] * t_fit + coeffs[1]
        ss_res = np.sum((log_s - pred) ** 2)
        ss_tot = np.sum((log_s - np.mean(log_s)) ** 2)
        r2 = 1 - ss_res / max(ss_tot, 1e-12)

        return {
            "tau": float(tau),
            "tau_err": float(tau_err),
            "k_bleach": float(-slope),
            "k_bleach_err": float(slope_err),
            "r_squared": float(r2),
            "n_events": int(n),
        }
    except Exception:
        return None


# --- PHOTOPHYSICS ANALYSIS ---

def detect_bleach_step(trace, window=5, threshold=3.0, min_step_adu=None):
    """Detect the terminal photobleaching step in an intensity trace.

    Strategy: scan the smoothed trace for negative jumps that exceed
    ``threshold * sigma_diff``. For each candidate, check that the post-step
    region stays sustained at a low level (not just a brief blink-down). The
    earliest validated candidate is returned -- that's the terminal bleach.
    A blink-down is rejected because the trace recovers afterwards, so its
    post-region still contains pre-bleach signal.

    Parameters
    ----------
    trace : array-like
        Per-frame intensity values (ADU, background-subtracted).
    window : int
        Uniform-filter width for smoothing before differentiation.
    threshold : float
        Candidate step must exceed ``threshold * std(diff)``.
    min_step_adu : float or None
        Optional hard floor on the step amplitude (ADU).

    Returns
    -------
    int or None
        Frame index of the terminal bleach step, or None if not detected.
    """
    n = len(trace)
    if n < 2 * window:
        return None
    smoothed = uniform_filter(trace.astype(float), size=window)
    diff = np.diff(smoothed)
    sigma = np.std(diff)
    if sigma < 1e-9:
        return None

    # Robust noise floor: median of the lowest 10% of smoothed values.
    # If the molecule bleached, this is the post-bleach plateau.
    tail_n = max(window, n // 10)
    floor = float(np.median(np.sort(smoothed)[:tail_n]))
    # Robust noise scale: MAD of the lowest 10% (post-bleach scatter).
    floor_scatter = float(np.median(np.abs(np.sort(smoothed)[:tail_n] - floor))) * 1.4826
    floor_scatter = max(floor_scatter, sigma)

    # Candidate frames: significant negative steps.
    candidates = np.where(diff < -threshold * sigma)[0]
    if min_step_adu is not None:
        candidates = candidates[np.abs(diff[candidates]) > min_step_adu]
    if len(candidates) == 0:
        return None

    # A candidate qualifies as the terminal bleach if the rest of the trace
    # AFTER it stays sustained near the noise floor:
    #   mean(post)  <= floor + 2 * floor_scatter     (post is at background)
    #   AND post region exists and has length >= window.
    # The earliest such candidate is the terminal step (a blink at frame B
    # with recovery at frame R won't qualify because mean(trace[B+1:]) still
    # contains the bright span between R and the real bleach).
    high_thresh = floor + 2.0 * floor_scatter

    for c in candidates:
        post = smoothed[c + 1:]
        if len(post) < window:
            continue
        if np.mean(post) <= high_thresh:
            return int(c)

    # Fallback: no candidate had a sustained-low post region. This typically
    # means the molecule blinked but didn't fully bleach within the movie.
    # Return None rather than the largest-blink frame, so the caller treats
    # it as "no_bleach" instead of computing a truncated photon budget.
    return None


def classify_trace(trace, min_snr=3.0, max_blink_frac=0.3):
    """
    Classify a trace as good/bad for analysis.
    Returns (is_good, reason_str).
    """
    if len(trace) < 10:
        return False, "too_short"
    med = np.median(trace)
    std = np.std(trace)
    if std < 1e-9:
        return False, "flat"
    snr = med / std
    if snr < min_snr:
        return False, f"low_snr ({snr:.1f})"
    blink = np.sum(trace < med * 0.5) / len(trace)
    if blink > max_blink_frac:
        return False, f"blinking ({blink:.0%})"
    return True, "good"


def compute_trace_photophysics(trace_don, trace_acc, fps=10.0,
                                adu_per_photon=187.5, cam=None, n_pixels=0,
                                bleach_threshold=2.5):
    """Photophysics for a donor-acceptor trace pair.

    Parameters
    ----------
    trace_don : array-like
        Per-frame donor intensity (ADU, background-subtracted).
    trace_acc : array-like
        Per-frame acceptor intensity (ADU, background-subtracted).
    fps : float
        Camera frame rate (frames/s). Used to convert frame indices to seconds.
    adu_per_photon : float
        Scalar conversion: ADU / photon. Used when ``cam`` is None.
        Default 187.5 = em_gain * qe / preamp (500 * 0.9 / 2.4) for our EMCCD.
        No offset correction is applied here because ``aperture_intensity``
        already background-subtracts, removing the camera offset.
    cam : CameraModel or None
        Camera model for ADU -> photon conversion. Takes priority over
        ``adu_per_photon``. Must be used with ``n_pixels=0`` for
        background-subtracted traces (our standard pipeline).
    n_pixels : int
        Pixels contributing to adu_sum for camera offset correction.
        **Must be 0 for background-subtracted traces** (default), because
        ``aperture_intensity`` already removes the camera offset via local
        background subtraction. Use non-zero only for raw (un-subtracted) sums.

    Returns
    -------
    dict
        Keys include ``snr``, ``n_photons_don`` (photons), ``n_photons_acc``
        (photons), ``n_photons_total`` (photons), ``photon_rate_hz``
        (photons/s, mean pre-bleach donor+acceptor rate),
        ``bleach_frame``, ``bleach_time_s``, ``bleach_class``, etc.
    """
    n = len(trace_don)
    if n < 4:
        return {"valid": False, "reason": "too_short"}

    # Bleach detection on donor trace
    bleach_f = detect_bleach_step(trace_don, window=5, threshold=bleach_threshold)

    if bleach_f is not None and bleach_f >= 3:
        pre_don = trace_don[:bleach_f]
        post_don = trace_don[bleach_f:]
        pre_acc = trace_acc[:bleach_f] if len(trace_acc) >= bleach_f else trace_acc
    else:
        pre_don = trace_don
        post_don = np.array([])
        pre_acc = trace_acc
        bleach_f = None

    n_pre = max(len(pre_don), 1)

    # SNR: pre-bleach signal / pre-bleach std
    pre_mean = float(np.mean(pre_don))
    pre_std = float(np.std(pre_don)) if n_pre > 1 else 1.0
    snr = pre_mean / max(pre_std, 1e-9)
    # Uncertainty on SNR (propagation from finite sample)
    snr_err = snr * np.sqrt(1.0 / (2.0 * max(n_pre - 1, 1)))

    acc_mean = float(np.mean(pre_acc)) if len(pre_acc) > 0 else 0.0

    # Photon budget (photons) and per-frame photon rate (photons/s)
    don_sum = float(np.sum(np.clip(pre_don, 0, None)))
    acc_sum = float(np.sum(np.clip(pre_acc, 0, None)))
    don_mean_adu = float(np.mean(np.clip(pre_don, 0, None)))
    acc_mean_adu = float(np.mean(np.clip(pre_acc, 0, None))) if len(pre_acc) > 0 else 0.0

    if cam is not None:
        # Full camera model: (adu_sum - offset*n_pixels) * preamp / em_gain / qe
        # Total budget sums over n_pre frames -> total n_pixels = n_pixels * n_pre
        n_pre_acc = max(len(pre_acc), 1)
        n_photons_don = cam.adu_to_photons(don_sum, n_pixels * n_pre)
        n_photons_acc = cam.adu_to_photons(acc_sum, n_pixels * n_pre_acc)
        # Per-frame rate from mean ADU/frame -> photons/frame -> photons/s
        photon_rate_hz = (cam.adu_to_photons(don_mean_adu, n_pixels) +
                          cam.adu_to_photons(acc_mean_adu, n_pixels)) * fps
    else:
        conv = max(adu_per_photon, 1e-6)
        n_photons_don = don_sum / conv
        n_photons_acc = acc_sum / conv
        photon_rate_hz = (don_mean_adu + acc_mean_adu) / conv * fps

    n_photons_total = n_photons_don + n_photons_acc
    # Poisson uncertainty
    n_photons_err = float(np.sqrt(max(n_photons_total, 1.0)))

    # Time to bleach
    if bleach_f is not None:
        bleach_time_s = float(bleach_f) / fps
        bleach_time_err_s = 5.0 / fps   # +/-5 frames from step-detection window
    else:
        bleach_time_s = np.nan
        bleach_time_err_s = np.nan

    # Bleach classification: noise-floor aware. Single-step if post-bleach mean
    # is at the pre-bleach noise scale OR clearly below 25% of pre-bleach signal.
    if n < 8:
        bleach_class = "short"
    elif bleach_f is not None:
        if len(post_don) > 3:
            post_mean = float(np.mean(post_don))
            noise_floor = pre_std
            if post_mean < noise_floor or post_mean < 0.25 * pre_mean:
                bleach_class = "single_step"
            else:
                bleach_class = "multi_step"
        else:
            bleach_class = "single_step"
    else:
        bleach_class = "no_bleach"

    # Blinking — require 2+ consecutive frames below 50% of median to avoid
    # counting single-frame noise spikes as blink events.
    if len(pre_don) > 10:
        thresh = np.median(pre_don) * 0.5
        below = pre_don < thresh
        sustained = below[:-1] & below[1:]
        blinks = int(np.sum((~np.concatenate([[False], sustained[:-1]])) & sustained))
    else:
        blinks = 0

    # Donor-acceptor anti-correlation (smFRET signature, negative = anti-corr)
    if len(pre_don) > 3 and len(pre_acc) > 3:
        ml = min(len(pre_don), len(pre_acc))
        don_z = pre_don[:ml] - pre_mean
        acc_z = pre_acc[:ml] - acc_mean
        denom = np.std(pre_don[:ml]) * np.std(pre_acc[:ml])
        don_acc_anticorr = float(-np.mean(don_z * acc_z) / max(denom, 1e-9))
    else:
        don_acc_anticorr = np.nan

    return {
        "valid": True,
        "snr": snr,
        "snr_err": snr_err,
        "n_photons_don": n_photons_don,       # photons
        "n_photons_acc": n_photons_acc,       # photons
        "n_photons_total": n_photons_total,   # photons
        "n_photons_err": n_photons_err,       # photons (Poisson)
        "photon_rate_hz": float(photon_rate_hz),  # photons/s, mean pre-bleach don+acc
        "bleach_frame": bleach_f,
        "bleach_time_s": bleach_time_s,       # s
        "bleach_time_err_s": bleach_time_err_s,  # s
        "bleach_class": bleach_class,
        "blink_count": blinks,
        "don_acc_anticorr": don_acc_anticorr,
        "pre_bleach_mean_don": pre_mean,      # ADU/frame
        "pre_bleach_mean_acc": acc_mean,      # ADU/frame
        "n_pre_frames": n_pre,
    }


def analyze_population_photophysics(traces_don, traces_acc, fps=10.0,
                                     adu_per_photon=187.5, cam=None,
                                     n_pixels=0, photon_budget_mode='total',
                                     min_snr=0.0, bleach_threshold=2.5):
    """Run photophysics on all molecules.

    Parameters
    ----------
    traces_don : list of array-like
        Per-molecule donor intensity traces (ADU, background-subtracted).
    traces_acc : list of array-like
        Per-molecule acceptor intensity traces (ADU, background-subtracted).
    fps : float
        Camera frame rate (frames/s).
    adu_per_photon : float
        Legacy scalar conversion (ADU/photon). Used when ``cam`` is None.
    cam : CameraModel or None
        Camera model for proper ADU -> photon conversion. If provided, takes
        priority over ``adu_per_photon``.
    n_pixels : int
        Aperture size in pixels (default 0 for bg-subtracted traces). Passed to ``cam``.
    photon_budget_mode : {'total', 'rate'}
        Controls which photon metric is primary in the summary:
        ``'total'`` reports summed pre-bleach photons (photons);
        ``'rate'`` reports mean pre-bleach photon rate (photons/s).
        Both values are always included in the summary dict.
    min_snr : float
        Minimum pre-bleach SNR for a molecule to be included in population
        statistics. Molecules below this threshold are counted in ``n_total``
        and ``n_rejected_snr`` but excluded from all summary metrics.
        Default 0.0 (no filter). Recommended: 1.0 for real single molecules.

    Returns
    -------
    tuple[dict, list]
        ``(summary_dict, per_molecule_list)``. The summary contains population
        statistics; each entry of per_molecule_list is the dict from
        ``compute_trace_photophysics``.
    """
    results = []
    for td, ta in zip(traces_don, traces_acc):
        r = compute_trace_photophysics(
            np.asarray(td, dtype=float),
            np.asarray(ta, dtype=float),
            fps=fps, adu_per_photon=adu_per_photon, cam=cam, n_pixels=n_pixels,
            bleach_threshold=bleach_threshold)
        results.append(r)

    all_valid = [r for r in results if r["valid"]]
    n_rejected_snr = sum(1 for r in all_valid if r["snr"] < min_snr)
    valid = [r for r in all_valid if r["snr"] >= min_snr]
    if not valid:
        return None, results

    snrs = np.array([r["snr"] for r in valid])
    snr_errs = np.array([r["snr_err"] for r in valid])
    photons = np.array([r["n_photons_total"] for r in valid])
    rates_hz = np.array([r["photon_rate_hz"] for r in valid])
    btimes = np.array([r["bleach_time_s"] for r in valid
                       if not np.isnan(r["bleach_time_s"])])
    classes = [r["bleach_class"] for r in valid]
    blinks = np.array([r["blink_count"] for r in valid])
    anticorr = np.array([r["don_acc_anticorr"] for r in valid
                         if not np.isnan(r["don_acc_anticorr"])])

    n = len(valid)
    q25 = np.percentile
    summary = {
        "n_total": len(results),
        "n_valid": n,
        "n_rejected_snr": n_rejected_snr,
        "min_snr_applied": min_snr,
        "photon_budget_mode": photon_budget_mode,
        # SNR
        "snr_mean": float(np.mean(snrs)),
        "snr_std": float(np.std(snrs)),
        "snr_median": float(np.median(snrs)),
        "snr_mean_err": float(np.std(snrs) / np.sqrt(n)),   # SEM
        "snr_values": snrs,
        # Photon budget - total pre-bleach photons (photons)
        "photons_mean": float(np.mean(photons)),
        "photons_median": float(np.median(photons)),
        "photons_std": float(np.std(photons)),
        "photons_q25": float(q25(photons, 25)),
        "photons_q75": float(q25(photons, 75)),
        "photons_values": photons,
        # Photon rate - mean pre-bleach don+acc photon rate (photons/s)
        # Comparable to MATLAB TrajAnalyzeme.m Init_Intensity units
        "photon_rate_hz_mean": float(np.mean(rates_hz)),
        "photon_rate_hz_median": float(np.median(rates_hz)),
        "photon_rate_hz_std": float(np.std(rates_hz)),
        "photon_rate_hz_q25": float(q25(rates_hz, 25)),
        "photon_rate_hz_q75": float(q25(rates_hz, 75)),
        "photon_rate_hz_values": rates_hz,
        # Bleach time
        "bleach_time_median": float(np.median(btimes)) if len(btimes) else np.nan,
        "bleach_time_q25": float(q25(btimes, 25)) if len(btimes) > 1 else np.nan,
        "bleach_time_q75": float(q25(btimes, 75)) if len(btimes) > 1 else np.nan,
        "bleach_time_mean": float(np.mean(btimes)) if len(btimes) else np.nan,
        "bleach_time_std": float(np.std(btimes)) if len(btimes) > 1 else np.nan,
        "bleach_time_values": btimes,
        # Bleach classification
        "n_single_step": sum(c == "single_step" for c in classes),
        "n_multi_step": sum(c == "multi_step" for c in classes),
        "n_no_bleach": sum(c == "no_bleach" for c in classes),
        "n_short": sum(c == "short" for c in classes),
        "frac_single_step": sum(c == "single_step" for c in classes) / n,
        # Blinking
        "blink_mean": float(np.mean(blinks)),
        "blink_std": float(np.std(blinks)),
        # Anti-correlation
        "anticorr_mean": float(np.mean(anticorr)) if len(anticorr) else np.nan,
        "anticorr_std": float(np.std(anticorr)) if len(anticorr) > 1 else np.nan,
    }
    return summary, results


def compute_single_trace_photophysics(trace, fps=10.0, adu_per_photon=187.5,
                                       cam=None, n_pixels=0,
                                       bleach_threshold=2.5):
    """Photophysics for single-channel data (no acceptor trace).

    Parameters
    ----------
    trace : array-like
        Per-frame intensity values (ADU, background-subtracted).
    fps : float
        Camera frame rate (frames/s).
    adu_per_photon : float
        Scalar conversion (ADU/photon). Used when ``cam`` is None.
        Default 187.5 = em_gain * qe / preamp for our EMCCD.
    cam : CameraModel or None
        Camera model for ADU -> photon conversion. Takes priority over
        ``adu_per_photon``. Use with ``n_pixels=0`` for bg-subtracted traces.
    n_pixels : int
        Pixels for camera offset correction. Default 0 because traces from
        ``extract_trace`` are already background-subtracted.

    Returns
    -------
    dict
        Keys include ``snr``, ``n_photons`` (photons), ``photon_rate_hz``
        (photons/s, mean pre-bleach rate), ``bleach_frame``, ``bleach_time_s``,
        ``bleach_class``, etc.
    """
    n = len(trace)
    if n < 4:
        return {"valid": False, "reason": "too_short"}

    bleach_f = detect_bleach_step(trace, window=5, threshold=bleach_threshold)

    if bleach_f is not None and bleach_f >= 3:
        pre = trace[:bleach_f]
        post = trace[bleach_f:]
    else:
        pre = trace
        post = np.array([])
        bleach_f = None

    n_pre = max(len(pre), 1)
    pre_mean = float(np.mean(pre))
    pre_std = float(np.std(pre)) if n_pre > 1 else 1.0
    snr = pre_mean / max(pre_std, 1e-9)
    snr_err = snr * np.sqrt(1.0 / (2.0 * max(n_pre - 1, 1)))

    pre_sum = float(np.sum(np.clip(pre, 0, None)))
    pre_mean_clipped = float(np.mean(np.clip(pre, 0, None)))

    if cam is not None:
        # Full camera model: total budget sums over n_pre frames
        n_photons = cam.adu_to_photons(pre_sum, n_pixels * n_pre)
        # Per-frame rate: photons/frame -> photons/s
        photon_rate_hz = cam.adu_to_photons(pre_mean_clipped, n_pixels) * fps
    else:
        conv = max(adu_per_photon, 1e-6)
        n_photons = pre_sum / conv
        photon_rate_hz = pre_mean_clipped / conv * fps  # photons/s

    n_photons_err = float(np.sqrt(max(n_photons, 1.0)))

    if bleach_f is not None:
        bleach_time_s = float(bleach_f) / fps
        bleach_time_err_s = 5.0 / fps
    else:
        bleach_time_s = np.nan
        bleach_time_err_s = np.nan

    # Bleach classification
    # Uses pre-bleach noise floor (pre_std) as the reference for "at background",
    # so low-SNR traces aren't wrongly classified as multi-step just because
    # post-bleach noise averages above 25% of a small pre-bleach mean.
    if n < 8:
        bleach_class = "short"
    elif bleach_f is not None:
        if len(post) > 3:
            post_mean = float(np.mean(post))
            # Single-step if post is at the noise floor OR clearly below 25% of pre
            noise_floor = pre_std  # pre-bleach std ≈ camera noise after bleach
            if post_mean < noise_floor or post_mean < 0.25 * pre_mean:
                bleach_class = "single_step"
            else:
                bleach_class = "multi_step"
        else:
            bleach_class = "single_step"
    else:
        bleach_class = "no_bleach"

    # Blinking — require 2+ consecutive frames below 50% of median to avoid
    # counting single-frame noise spikes as blink events
    if len(pre) > 10:
        thresh = np.median(pre) * 0.5
        below = pre < thresh
        # sustained dip: frame i AND frame i+1 both below threshold
        sustained = below[:-1] & below[1:]
        # count transitions into a sustained dip
        blinks = int(np.sum((~np.concatenate([[False], sustained[:-1]])) & sustained))
    else:
        blinks = 0

    return {
        "valid": True,
        "snr": snr,
        "snr_err": snr_err,
        "n_photons": n_photons,
        "n_photons_err": n_photons_err,
        "photon_rate_hz": photon_rate_hz,
        "n_photons_don": n_photons,
        "n_photons_acc": 0.0,
        "n_photons_total": n_photons,
        "bleach_frame": bleach_f,
        "bleach_time_s": bleach_time_s,
        "bleach_time_err_s": bleach_time_err_s,
        "bleach_class": bleach_class,
        "blink_count": blinks,
        "don_acc_anticorr": np.nan,
        "pre_bleach_mean_don": pre_mean,
        "pre_bleach_mean_acc": 0.0,
        "n_pre_frames": n_pre,
    }


# --- SESSION SAVE/LOAD ---

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return super().default(obj)


def save_session(path, **kwargs):
    """Save analysis session to JSON."""
    with open(path, "w") as f:
        json.dump(kwargs, f, cls=NumpyEncoder, indent=2)


def load_session(path):
    """Load analysis session from JSON."""
    with open(path) as f:
        return json.load(f)
