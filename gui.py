"""
gui.py - PyGLIMPSE PyQt6 interface

Tabs: Load, Detection, Coloc, Traces, Photophysics, FRET, Filtering, Export.
Single-channel mode disables Coloc/FRET/Filtering tabs.
"""

import sys, os, json
import numpy as np
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTabWidget, QGroupBox, QGridLayout,
    QSpinBox, QDoubleSpinBox, QCheckBox, QProgressBar, QMessageBox,
    QLineEdit, QStatusBar, QComboBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QAction

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure
import matplotlib.ticker as mticker

from core import (
    load_tiff, load_image, safe_mean_frames, mean_over_ranges,
    read_emccd_calibration,
    detect_spots, detect_spots_simple, compute_snr,
    aperture_intensity, extract_trace,
    nn_pairs_onetoone, register_beads, register_per_sample,
    colocalize_bayesian,
    compute_raw_ES, compute_perframe_ES,
    estimate_alpha_delta, partial_correct,
    estimate_gamma_beta, fully_correct, bootstrap_gamma_beta,
    detect_bleach_step, classify_trace,
    compute_trace_photophysics, compute_single_trace_photophysics,
    analyze_population_photophysics,
    bootstrap_median_ci, fit_bleach_exponential,
    save_session, load_session, NumpyEncoder,
)

# --- HELPERS ---

class MplCanvas(QWidget):
    def __init__(self, parent=None, figsize=(8, 5)):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=110)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavToolbar(self.canvas, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
    def clear(self):
        self.fig.clear(); self.canvas.draw()
    def draw(self):
        self.fig.tight_layout(pad=1.2); self.canvas.draw()


def _spin(val, lo, hi, step=1, decimals=None, suffix=""):
    if decimals is not None:
        w = QDoubleSpinBox(); w.setDecimals(decimals); w.setSingleStep(step)
    else:
        w = QSpinBox(); w.setSingleStep(int(step))
    w.setRange(lo, hi); w.setValue(val)
    if suffix: w.setSuffix(f" {suffix}")
    return w

def _row(grid, r, label, widget):
    grid.addWidget(QLabel(label), r, 0)
    grid.addWidget(widget, r, 1)
    return widget

def _parse_range(text):
    parts = text.strip().split(":")
    return (int(parts[0]), int(parts[1]))

def _parse_ranges(text):
    out = []
    for tok in text.strip().split(","):
        tok = tok.strip()
        if ":" in tok:
            a, b = tok.split(":")
            out.append((int(a), int(b)))
    return out if out else [(0, 50)]

def _auto_bins(nbins, n, cap):
    return nbins if nbins > 0 else min(cap, n // 2 + 2)

def _btn(text, color, callback):
    b = QPushButton(text)
    b.setStyleSheet(f"background-color: {color}; color: white; "
                    f"font-weight: bold; padding: 8px;")
    b.clicked.connect(callback)
    return b


# --- MAIN WINDOW ---

class PyGLIMPSE(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyGLIMPSE - Single/Dual-Channel TIRF Analysis")
        self.setMinimumSize(1350, 820)

        # Mode
        self._mode = "dual"   # "single" or "dual"

        # Experimental data state
        self.don_stack = self.acc_stack = None
        self.don_path = self.acc_path = ""

        # EMCCD sensitivity (e-/ADU) for ADU->photon; overridden per-file when a
        # matching .fits sidecar reports the camera's recorded SNTVTY.
        self._emccd_preamp = self._EMCCD_PREAMP

        # Calibration state
        self.bead_transform = None
        self.bead_info = {}

        # Detection / colocalization state
        self.spots_don = np.empty((0, 2))
        self._trace_pair_idx = []
        self._region_detections = []
        self.spots_acc = np.empty((0, 2))
        self.coloc_result = None

        # Trace state
        self.traces_don = []
        self.traces_acc = []
        self.F_DD = self.F_DA = self.F_AA = np.array([])
        # Display position -> real trace index (for sort-by-type while scrolling)
        self._trace_order = []

        # Photophysics state
        self._phys_summary = None
        self._phys_results = []

        # Multi-region state
        self._region_stacks = []   # list of (path, stack)
        self._region_counts = []   # list of (name, n_spots, n_traces)

        # Photophysics table (export-only)
        self._phys_table_data = None  # (col_labels, table_rows)

        # Correction factor state
        self.alpha = self.delta = 0.0
        self.gamma = self.beta = 1.0
        self.gamma_ci = self.beta_ci = (np.nan, np.nan)
        self.gamma_std = self.beta_std = np.nan
        self._corr_Ep = [None, None]
        self._corr_Sp = [None, None]

        self._build_ui()
        self.statusBar().showMessage("Ready")

    @property
    def is_single(self):
        return self._mode == "single"

    def _adu_per_photon(self):
        return float(self.sp_conv.value())

    def _build_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tabs.addTab(self._build_tab_load(),      "1. Load")
        self.tabs.addTab(self._build_tab_detect(),     "2. Detection")
        self._coloc_tab = self._build_tab_coloc()
        self.tabs.addTab(self._coloc_tab,              "3. Colocalization")
        self.tabs.addTab(self._build_tab_traces(),     "4. Traces")
        self.tabs.addTab(self._build_tab_photophys(),  "5. Photophysics")
        self._fret_tab = self._build_tab_fret()
        self.tabs.addTab(self._fret_tab,               "6. FRET")
        self._filter_tab = self._build_tab_filter()
        self.tabs.addTab(self._filter_tab,             "7. Filtering")
        self.tabs.addTab(self._build_tab_export(),     "8. Export")

        menu = self.menuBar()
        fm = menu.addMenu("File")
        a1 = QAction("Save Session...", self); a1.triggered.connect(self._save_session); fm.addAction(a1)
        a2 = QAction("Load Session...", self); a2.triggered.connect(self._load_session); fm.addAction(a2)

    def _set_mode(self, mode_text):
        self._mode = "single" if "Single" in mode_text else "dual"
        is_dual = not self.is_single
        # Coloc is tab index 2, FRET is 5, Filtering is 6
        self.tabs.setTabEnabled(2, is_dual)
        self.tabs.setTabEnabled(5, is_dual)
        self.tabs.setTabEnabled(6, is_dual)
        self.btn_acc.setEnabled(is_dual)
        if self.is_single:
            self.lbl_acc.setText("(not needed in single-channel mode)")
            self.le_aa.setEnabled(False)
        else:
            self.lbl_acc.setText("--")
            self.le_aa.setEnabled(True)
        self.statusBar().showMessage(
            f"Mode: {'single' if self.is_single else 'dual'}-channel")

    # EMCCD ADU/photon = em_gain * qe / preamp(=sensitivity, e-/ADU).
    # 2.4 is only a fallback default; the real per-acquisition sensitivity is
    # read from a matching .fits sidecar (Andor SNTVTY) when one exists.
    _EMCCD_QE = 0.9
    _EMCCD_PREAMP = 2.4

    def _camera_changed(self, cam_text):
        if "sCMOS" in cam_text:
            self.sp_gain.setValue(1)
            self.sp_conv.setValue(0.49)
        else:
            # Default EM gain on this rig is 300 -> ADU/photon = 112.5
            self.sp_gain.setValue(300)
            self._sync_conv_from_gain()

    def _sync_conv_from_gain(self):
        """Recompute ADU/photon from EM gain when in EMCCD mode."""
        if "sCMOS" in self.cmb_camera.currentText():
            return
        g = float(self.sp_gain.value())
        conv = g * self._EMCCD_QE / self._emccd_preamp
        # Block recursive signals while we set the value
        self.sp_conv.blockSignals(True)
        self.sp_conv.setValue(conv)
        self.sp_conv.blockSignals(False)

    # --- TAB 1: LOAD ---
    def _build_tab_load(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("File Loading & Parameters"); cg = QGridLayout(ctrl); r = 0

        cg.addWidget(QLabel("Mode:"), r, 0)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Dual Channel (Donor + Acceptor)",
                                 "Single Channel"])
        self.cmb_mode.currentTextChanged.connect(self._set_mode)
        cg.addWidget(self.cmb_mode, r, 1); r += 1

        cg.addWidget(QLabel("Camera:"), r, 0)
        self.cmb_camera = QComboBox()
        self.cmb_camera.addItems(["EMCCD (e.g. Andor iXon)",
                                   "sCMOS (e.g. ONI, Hamamatsu)"])
        self.cmb_camera.currentTextChanged.connect(self._camera_changed)
        cg.addWidget(self.cmb_camera, r, 1); r += 1

        cg.addWidget(QLabel(""), r, 0); r += 1

        self.lbl_don = QLabel("--")
        cg.addWidget(_btn("Load Donor / Channel TIFF", "#388E3C",
                          lambda: self._load_ch("donor")), r, 0)
        cg.addWidget(self.lbl_don, r, 1); r += 1
        self.lbl_acc = QLabel("--")
        self.btn_acc = _btn("Load Acceptor TIFF", "#1976D2",
                            lambda: self._load_ch("acceptor"))
        cg.addWidget(self.btn_acc, r, 0)
        cg.addWidget(self.lbl_acc, r, 1); r += 1
        cg.addWidget(QLabel(""), r, 0); r += 1

        self.sp_pixel = _row(cg, r, "Pixel size (nm):",
                             _spin(167.0, 1, 1000, 1, 1)); r += 1
        self.sp_fps   = _row(cg, r, "Frame rate (Hz):",
                             _spin(10.0, 0.1, 1000, 1, 1)); r += 1
        self.sp_gain  = _row(cg, r, "EM gain:",
                             _spin(300, 1, 5000)); r += 1
        self.sp_gain.valueChanged.connect(lambda _v: self._sync_conv_from_gain())
        # Default starts consistent with EM gain 300: ADU/photon = 300*0.9/2.4 = 112.5
        self.sp_conv  = _row(cg, r, "ADU / photon:",
                             _spin(112.5, 0.01, 5000, 0.1, 2)); r += 1
        cg.addWidget(QLabel("  (EMCCD: auto = em_gain\u00d70.9/2.4; sCMOS ~ 0.5-2)"), r, 0, 1, 2); r += 1
        cg.addWidget(QLabel(""), r, 0); r += 1
        cg.addWidget(QLabel("DD range (start:end):"), r, 0)
        self.le_dd = QLineEdit("0:500"); cg.addWidget(self.le_dd, r, 1); r += 1
        cg.addWidget(QLabel("AA ranges (s:e,s:e):"), r, 0)
        self.le_aa = QLineEdit("0:50"); cg.addWidget(self.le_aa, r, 1); r += 1
        cg.addWidget(QLabel(""), r, 0); r += 1
        cg.addWidget(QLabel("── Multi-Region (same session) ──"), r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Load Multiple Region TIFFs...", "#00838F",
                          self._load_multi_regions), r, 0, 1, 2); r += 1
        self.lbl_multi = QLabel("No regions loaded")
        self.lbl_multi.setWordWrap(True)
        cg.addWidget(self.lbl_multi, r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Clear Regions", "#546E7A",
                          self._clear_regions), r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_load = MplCanvas(figsize=(6, 4))
        lay.addWidget(ctrl, 1); lay.addWidget(self.mpl_load, 2)
        return w

    def _load_ch(self, which):
        path, _ = QFileDialog.getOpenFileName(
            self, f"{which} image", "",
            "Image stacks (*.tif *.tiff *.fits *.fit *.fts)")
        if not path: return
        try: stack = load_image(path)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e)); return
        if which == "donor":
            self.don_stack = stack; self.don_path = path
            self.lbl_don.setText(
                f"{os.path.basename(path)} {stack.shape}")
            if self.is_single:
                self.le_dd.setText(f"0:{stack.shape[0]}")
        else:
            self.acc_stack = stack; self.acc_path = path
            self.lbl_acc.setText(
                f"{os.path.basename(path)} {stack.shape}")
        self._apply_fits_sidecar(path)
        self._preview_load()

    def _apply_fits_sidecar(self, tiff_path):
        """Sync EM gain / ADU-per-photon / fps from the FITS header.

        Andor Solis records the true acquisition calibration (EM gain,
        sensitivity in e-/ADU, cycle time) in the FITS header. When a FITS
        stack is loaded directly the header is read from that file; for an
        exported TIFF (which carries none of it) we look for a matching .fits
        sidecar. Without this the GUI falls back to the hardcoded 2.4 e-/ADU
        sensitivity and under-counts photons by sensitivity/2.4 (e.g.
        7.79/2.4 ~ 3.3x). No-op for sCMOS or when no FITS header is found.
        """
        if "sCMOS" in self.cmb_camera.currentText():
            return
        base, ext = os.path.splitext(tiff_path)
        if ext.lower() in (".fits", ".fit", ".fts"):
            fits_path = tiff_path
        else:
            fits_path = next((c for c in (base + ".fits", base + ".fit",
                                          base + ".fts")
                              if os.path.exists(c)), None)
        if fits_path is None:
            return
        try:
            cal = read_emccd_calibration(fits_path, qe=self._EMCCD_QE)
        except Exception:
            return
        msgs = []
        if cal.get("sensitivity"):
            self._emccd_preamp = cal["sensitivity"]
            msgs.append(f"sensitivity {cal['sensitivity']:.2f} e-/ADU")
        if cal.get("em_gain"):
            self.sp_gain.setValue(int(round(cal["em_gain"])))
            msgs.append(f"EM gain {int(round(cal['em_gain']))}")
        # Recompute conv explicitly: setValue won't fire if the gain is unchanged.
        self._sync_conv_from_gain()
        if cal.get("fps"):
            self.sp_fps.setValue(cal["fps"])
            msgs.append(f"{cal['fps']:.2f} Hz")
        if msgs:
            self.statusBar().showMessage(
                f"Camera calibration from {os.path.basename(fits_path)}: "
                + ", ".join(msgs)
                + f"  ->  {self.sp_conv.value():.1f} ADU/photon")

    def _load_multi_regions(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Region images (same session)", "",
            "Image stacks (*.tif *.tiff *.fits *.fit *.fts)")
        if not paths: return
        self._region_stacks = []
        failed = []
        for p in sorted(paths):
            try:
                s = load_image(p)
                self._region_stacks.append((p, s))
            except Exception as e:
                failed.append(f"{os.path.basename(p)}: {e}")
        if failed:
            QMessageBox.warning(self, "Load errors", "\n".join(failed))
        n = len(self._region_stacks)
        if n == 0: return
        names = [os.path.basename(p) for p, _ in self._region_stacks]
        self.lbl_multi.setText(f"{n} regions: " + ", ".join(names))
        # Preview using first region
        self.don_stack = self._region_stacks[0][1]
        self.don_path = self._region_stacks[0][0]
        self.lbl_don.setText(
            f"[Region 1/{n}] {names[0]} {self.don_stack.shape}")
        if self.is_single:
            self.le_dd.setText(f"0:{self.don_stack.shape[0]}")
        self._apply_fits_sidecar(self.don_path)
        self._preview_load()
        self.statusBar().showMessage(
            f"{n} regions loaded — detect params from Tab 2, "
            f"then Extract Traces to pool all regions")

    def _clear_regions(self):
        self._region_stacks = []
        self._region_counts = []
        self.lbl_multi.setText("No regions loaded")
        self.statusBar().showMessage("Regions cleared")

    def _preview_load(self):
        self.mpl_load.clear()
        panels = []
        if self.don_stack is not None:
            panels.append(("Donor" if not self.is_single else "Channel",
                           self.don_stack))
        if self.acc_stack is not None and not self.is_single:
            panels.append(("Acceptor", self.acc_stack))
        for i, (t, s) in enumerate(panels):
            ax = self.mpl_load.fig.add_subplot(1, len(panels), i+1)
            ax.imshow(s.mean(axis=0), cmap="gray")
            ax.set_title(f"{t}\n{s.shape[0]} fr"); ax.axis("off")
        self.mpl_load.draw()

    # --- TAB 2: DETECTION ---
    def _build_tab_detect(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Detection"); cg = QGridLayout(ctrl); r = 0
        ctrl.setMaximumWidth(360)
        self.sp_sigma   = _row(cg, r, "PSF sigma (px):",
                               _spin(1.2, 0.5, 5, 0.1, 1)); r += 1
        self.sp_thresh  = _row(cg, r, "Threshold (sigma):",
                               _spin(3.5, 1, 15, 0.5, 1)); r += 1
        self.sp_mindist = _row(cg, r, "Min dist (px):",
                               _spin(4, 1, 20)); r += 1
        self.sp_tophat  = _row(cg, r, "Top-hat radius:",
                               _spin(7, 0, 20)); r += 1
        cg.addWidget(_btn("Detect Spots", "#2E7D32", self._detect),
                     r, 0, 1, 2); r += 1
        self.lbl_det = QLabel("")
        self.lbl_det.setWordWrap(True)
        cg.addWidget(self.lbl_det, r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_det = MplCanvas(figsize=(10, 6))
        lay.addWidget(ctrl, 0); lay.addWidget(self.mpl_det, 1)
        return w

    def _detect(self):
        if self.don_stack is None and not self._region_stacks:
            QMessageBox.warning(self, "!", "Load data first"); return
        dd = _parse_range(self.le_dd.text())
        sigma = self.sp_sigma.value()
        thr = self.sp_thresh.value()
        mind = self.sp_mindist.value()
        th = self.sp_tophat.value()
        tophat = th if th > 0 else None

        # --- Multi-region: detect on every region and show grid ---
        if self._region_stacks:
            self._region_detections = []
            for path, stack in self._region_stacks:
                f0 = min(dd[0], stack.shape[0] - 1)
                f1 = min(dd[1], stack.shape[0])
                img = safe_mean_frames(stack, f0, f1)
                spots, _ = detect_spots(
                    img, sigma, threshold_sigma=thr,
                    min_distance=mind, tophat_radius=tophat)
                self._region_detections.append(
                    (os.path.basename(path), img, spots))
            # Spots from first region drive single-channel preview elsewhere
            self.spots_don = self._region_detections[0][2]
            self.don_stack = self._region_stacks[0][1]

            self.mpl_det.clear()
            nr = len(self._region_detections)
            ncol = min(nr, 4)
            nrow = int(np.ceil(nr / ncol))
            counts = []
            for i, (nm, img, sp) in enumerate(self._region_detections):
                ax = self.mpl_det.fig.add_subplot(nrow, ncol, i + 1)
                ax.imshow(img, cmap="gray")
                if len(sp):
                    ax.scatter(sp[:, 0], sp[:, 1],
                               s=18, fc="none", ec="lime", lw=.6)
                short = nm if len(nm) <= 22 else nm[:19] + "..."
                ax.set_title(f"{short}\n{len(sp)} spots", fontsize=8)
                ax.axis("off")
                counts.append(len(sp))
            self.mpl_det.draw()
            total = sum(counts)
            self.lbl_det.setText(
                f"{nr} regions  |  total spots: {total}  "
                f"(min {min(counts)}, max {max(counts)}, "
                f"mean {total/nr:.0f})")
            return

        FDD = safe_mean_frames(self.don_stack, *dd)
        self.spots_don, _ = detect_spots(
            FDD, sigma, threshold_sigma=thr,
            min_distance=mind, tophat_radius=tophat)
        txt = f"{'Channel' if self.is_single else 'Donor'}: {len(self.spots_don)}"
        show_acc = (self.acc_stack is not None and not self.is_single)
        if show_acc:
            FDA = safe_mean_frames(self.acc_stack, *dd)
            self.spots_acc, _ = detect_spots(
                FDA, sigma,
                threshold_sigma=max(thr - 1, 1.5),
                min_distance=mind, tophat_radius=tophat)
            txt += f"  |  Acceptor: {len(self.spots_acc)}"
        self.lbl_det.setText(txt)
        self.mpl_det.clear()
        n = 2 if show_acc else 1
        ax1 = self.mpl_det.fig.add_subplot(1, n, 1)
        ax1.imshow(FDD, cmap="gray")
        if len(self.spots_don):
            ax1.scatter(self.spots_don[:,0], self.spots_don[:,1],
                        s=40, fc="none", ec="lime", lw=.8)
        ax1.set_title(
            f"{'Channel' if self.is_single else 'Donor'}"
            f" -- {len(self.spots_don)} spots"); ax1.axis("off")
        if n == 2:
            ax2 = self.mpl_det.fig.add_subplot(1, 2, 2)
            ax2.imshow(FDA, cmap="gray")
            if len(self.spots_acc):
                ax2.scatter(self.spots_acc[:,0], self.spots_acc[:,1],
                            s=40, fc="none", ec="cyan", lw=.8)
            ax2.set_title(f"Acceptor -- {len(self.spots_acc)}")
            ax2.axis("off")
        self.mpl_det.draw()

    # --- TAB 3: COLOCALIZATION (with Calibration sub-tab) ---
    def _build_tab_coloc(self):
        w = QWidget(); lay = QVBoxLayout(w)
        self.coloc_tabs = QTabWidget()
        self.coloc_tabs.addTab(self._build_subtab_coloc_main(),
                               "Colocalization")
        self.coloc_tabs.addTab(self._build_subtab_calib(),
                               "Calibration (Beads)")
        lay.addWidget(self.coloc_tabs)
        return w

    def _build_subtab_calib(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Bead Calibration"); cg = QGridLayout(ctrl); r = 0
        cg.addWidget(_btn("Load Bead Donor", "#5D4037",
                          lambda: self._load_bead("d")), r, 0, 1, 2); r += 1
        self.lbl_bd = QLabel("--")
        cg.addWidget(self.lbl_bd, r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Load Bead Acceptor", "#5D4037",
                          lambda: self._load_bead("a")), r, 0, 1, 2); r += 1
        self.lbl_ba = QLabel("--")
        cg.addWidget(self.lbl_ba, r, 0, 1, 2); r += 1
        self.sp_bead_cut = _row(cg, r, "Match cutoff (px):",
                                _spin(8.0, 1, 30, 1, 1)); r += 1
        cg.addWidget(_btn("Compute Registration", "#1565C0",
                          self._run_calib), r, 0, 1, 2); r += 1
        self.lbl_calib = QLabel("")
        cg.addWidget(self.lbl_calib, r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Save Matrix...", "#455A64", self._save_mat), r, 0)
        cg.addWidget(_btn("Load Matrix...", "#455A64", self._load_mat), r, 1)
        r += 1
        cg.setRowStretch(r, 1)
        self.mpl_calib = MplCanvas(figsize=(8, 4))
        lay.addWidget(ctrl, 1); lay.addWidget(self.mpl_calib, 3)
        return w

    def _build_subtab_coloc_main(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Colocalization"); cg = QGridLayout(ctrl); r = 0
        self.sp_csig   = _row(cg, r, "sigma_coloc (px):",
                              _spin(1.0, 0.1, 10, 0.1, 2)); r += 1
        self.sp_cprior = _row(cg, r, "Prior P(coloc):",
                              _spin(0.5, 0.01, 0.99, 0.05, 2)); r += 1
        self.sp_ccut   = _row(cg, r, "Cutoff (px):",
                              _spin(5.0, 1, 20, 0.5, 1)); r += 1
        cg.addWidget(_btn("Run Colocalization", "#6A1B9A",
                          self._coloc), r, 0, 1, 2); r += 1
        self.lbl_coloc = QLabel("")
        cg.addWidget(self.lbl_coloc, r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_coloc = MplCanvas(figsize=(13, 4))
        ctrl.setMaximumWidth(360)
        self.lbl_coloc.setWordWrap(True)
        lay.addWidget(ctrl, 0); lay.addWidget(self.mpl_coloc, 1)
        return w

    def _load_bead(self, which):
        path, _ = QFileDialog.getOpenFileName(
            self, "Bead image", "",
            "Image stacks (*.tif *.tiff *.fits *.fit *.fts)")
        if not path: return
        s = load_image(path)
        if which == "d":
            self._bead_d = s
            self.lbl_bd.setText(f"{os.path.basename(path)} {s.shape}")
        else:
            self._bead_a = s
            self.lbl_ba.setText(f"{os.path.basename(path)} {s.shape}")

    def _run_calib(self):
        if not hasattr(self, '_bead_d') or not hasattr(self, '_bead_a'):
            QMessageBox.warning(self, "Missing", "Load both bead TIFFs")
            return
        d_img = self._bead_d.mean(axis=0)
        a_img = self._bead_a.mean(axis=0)
        d_xy = detect_spots_simple(d_img, 0.03)
        a_xy = detect_spots_simple(a_img, 0.03)
        self.bead_transform, self.bead_info = register_beads(
            d_xy, a_xy, self.sp_bead_cut.value())
        i = self.bead_info
        self.lbl_calib.setText(
            f"{i['method']}\n{i['n_beads']} beads, "
            f"residual {i['median_residual']:.3f} px")
        self.mpl_calib.clear()
        ax = self.mpl_calib.fig.add_subplot(1, 1, 1)
        ax.imshow(a_img, cmap="gray")
        if len(d_xy):
            ax.scatter(*self.bead_transform(d_xy).T,
                       s=30, fc="none", ec="red", lw=.7, label="don->acc")
        if len(a_xy):
            ax.scatter(a_xy[:,0], a_xy[:,1],
                       s=30, fc="none", ec="cyan", lw=.7, label="acc")
        ax.set_title(f"Bead overlay -- {i['n_beads']} matched")
        ax.legend(fontsize=7); ax.axis("off")
        self.mpl_calib.draw()

    def _save_mat(self):
        if self.bead_transform is None: return
        p, _ = QFileDialog.getSaveFileName(
            self, "Save", "", "NumPy (*.npy);;JSON (*.json)")
        if not p: return
        if p.endswith(".npy"):
            np.save(p, self.bead_transform.params)
        else:
            save_session(p, matrix=self.bead_transform.params.tolist(),
                        info=self.bead_info)

    def _load_mat(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Load", "", "NumPy (*.npy);;JSON (*.json)")
        if not p: return
        from skimage.transform import AffineTransform
        if p.endswith(".npy"):
            m = np.load(p)
        else:
            m = np.array(load_session(p)["matrix"])
        self.bead_transform = AffineTransform(matrix=m)
        self.bead_info = {"method": "loaded", "n_beads": 0,
                          "median_residual": 0, "trustworthy": True}
        self.lbl_calib.setText(f"Loaded from {os.path.basename(p)}")

    def _coloc(self):
        if len(self.spots_don) == 0:
            QMessageBox.warning(self, "!", "Detect first"); return
        if self.acc_stack is None:
            QMessageBox.warning(self, "!", "Load acceptor"); return
        tf = (self.bead_transform if self.bead_transform
              else register_per_sample(
                  self.spots_don, self.spots_acc,
                  self.sp_ccut.value())[0])
        dd = _parse_range(self.le_dd.text())
        shape = safe_mean_frames(self.don_stack, *dd).shape
        self.coloc_result = colocalize_bayesian(
            self.spots_don, self.spots_acc, tf, shape,
            self.sp_csig.value(), self.sp_cprior.value(),
            self.sp_ccut.value())
        cr = self.coloc_result
        self.lbl_coloc.setText(
            f"Pairs: {cr['observed_n']} ({cr['observed_fraction']:.1%})\n"
            f"Chance: {cr['chance_fraction']:.1%}\n"
            f"Enrichment: {cr['enrichment']:.2f}x\n"
            f"High conf (P>0.5): {cr['n_high_confidence']}")
        self.mpl_coloc.clear()
        ax1 = self.mpl_coloc.fig.add_subplot(1, 3, 1)
        FDA = safe_mean_frames(self.acc_stack, *dd)
        ax1.imshow(FDA, cmap="gray")
        if len(cr["src_transformed"]):
            ax1.scatter(cr["src_transformed"][:,0],
                        cr["src_transformed"][:,1],
                        s=28, fc="none", ec="red", lw=.7,
                        label="don->acc")
        if len(self.spots_acc):
            ax1.scatter(self.spots_acc[:,0], self.spots_acc[:,1],
                        s=28, fc="none", ec="cyan", lw=.7, label="acc")
        ax1.set_title("Overlay"); ax1.legend(fontsize=7); ax1.axis("off")
        ax2 = self.mpl_coloc.fig.add_subplot(1, 3, 2)
        if len(cr["distances"]):
            ax2.hist(cr["distances"], bins=20, alpha=.7,
                     color="steelblue", edgecolor="white")
            ax2.axvline(np.median(cr["distances"]), color="red", ls="--",
                       label=f"median={np.median(cr['distances']):.2f}")
            ax2.legend(fontsize=8)
        ax2.set_xlabel("Pair distance (px)")
        ax2.set_title("Pair distances")

        # --- Coloc vs distance from image center ---
        ax3 = self.mpl_coloc.fig.add_subplot(1, 3, 3)
        h, w = shape
        cy, cx = h / 2.0, w / 2.0
        src_t = cr["src_transformed"]
        if len(src_t):
            r_all = np.sqrt((src_t[:, 0] - cx) ** 2
                            + (src_t[:, 1] - cy) ** 2)
            paired_idx = (cr["pairs"][:, 0]
                          if len(cr["pairs"]) else np.array([], int))
            r_paired = r_all[paired_idx] if len(paired_idx) else np.array([])
            r_max = float(np.sqrt(cx ** 2 + cy ** 2))
            edges = np.linspace(0, r_max, 9)
            tot, _ = np.histogram(r_all, bins=edges)
            col, _ = np.histogram(r_paired, bins=edges)
            with np.errstate(divide='ignore', invalid='ignore'):
                frac = np.where(tot > 0, col / tot, np.nan)
            centers = 0.5 * (edges[:-1] + edges[1:])
            # Wilson-style 1-sigma error bars on a binomial fraction
            se = np.where(tot > 0,
                          np.sqrt(np.maximum(frac * (1 - frac), 0) / np.maximum(tot, 1)),
                          np.nan)
            ax3.errorbar(centers, frac, yerr=se, fmt="o-",
                         color="#4A148C", ecolor="#9E9E9E",
                         capsize=3, lw=1.2, ms=5,
                         label="coloc fraction")
            ax3.axhline(cr["chance_fraction"], color="gray", ls=":",
                        lw=1, label=f"chance={cr['chance_fraction']:.2f}")
            ax3.set_ylim(0, max(1.0, np.nanmax(frac) * 1.1 if np.any(tot) else 1.0))
            for c, t in zip(centers, tot):
                ax3.text(c, -0.06, f"n={int(t)}",
                         ha="center", va="top",
                         fontsize=6, color="dimgray",
                         transform=ax3.get_xaxis_transform())
            ax3.legend(fontsize=7, loc="upper right")
        ax3.set_xlabel("Distance from image center (px)")
        ax3.set_ylabel("Coloc fraction")
        ax3.set_title("Coloc vs radial distance")
        self.mpl_coloc.draw()

    # --- TAB 4: TRACES ---
    def _build_tab_traces(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Trace Extraction"); cg = QGridLayout(ctrl); r = 0
        ctrl.setMaximumWidth(360)
        self.sp_apr = _row(cg, r, "Aperture r (px):", _spin(3, 1, 10)); r += 1
        self.sp_bgi = _row(cg, r, "BG inner (px):",  _spin(4, 1, 15)); r += 1
        self.sp_bgo = _row(cg, r, "BG outer (px):",  _spin(6, 2, 20)); r += 1
        cg.addWidget(_btn("Extract Traces", "#E65100", self._extract),
                     r, 0, 1, 2); r += 1
        self.lbl_tr = QLabel("")
        self.lbl_tr.setWordWrap(True)
        cg.addWidget(self.lbl_tr, r, 0, 1, 2); r += 1
        cg.addWidget(QLabel("Sort by:"), r, 0)
        self.cmb_trsort = QComboBox()
        self.cmb_trsort.addItems([
            "Detection order", "Bleach class",
            "Photon budget (high→low)", "SNR (high→low)",
            "Bleach time (early→late)"])
        self.cmb_trsort.currentTextChanged.connect(
            lambda _t: self._resort_traces())
        cg.addWidget(self.cmb_trsort, r, 1); r += 1
        cg.addWidget(QLabel("Molecule:"), r, 0)
        self.sp_mol = QSpinBox(); self.sp_mol.setRange(0, 0)
        self.sp_mol.valueChanged.connect(self._show_trace)
        cg.addWidget(self.sp_mol, r, 1); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_tr = MplCanvas(figsize=(8, 5))
        lay.addWidget(ctrl, 0); lay.addWidget(self.mpl_tr, 1)
        return w

    def _extract(self):
        dd = _parse_range(self.le_dd.text())
        rap = self.sp_apr.value()
        bgi = self.sp_bgi.value()
        bgo = self.sp_bgo.value()

        # --- Multi-region pooling (single-channel) ---
        if self._region_stacks:
            self.traces_don = []
            self.traces_acc = []
            self._trace_pair_idx = []
            self.F_DD = self.F_DA = self.F_AA = np.array([])
            self._region_counts = []
            th = self.sp_tophat.value()
            self.statusBar().showMessage(
                f"Pooling {len(self._region_stacks)} regions...")
            QApplication.processEvents()
            for path, stack in self._region_stacks:
                f0 = min(dd[0], stack.shape[0] - 1)
                f1 = min(dd[1], stack.shape[0])
                mean_img = safe_mean_frames(stack, f0, f1)
                spots, _ = detect_spots(
                    mean_img,
                    self.sp_sigma.value(),
                    threshold_sigma=self.sp_thresh.value(),
                    min_distance=self.sp_mindist.value(),
                    tophat_radius=th if th > 0 else None)
                count = 0
                for x, y in spots:
                    tr = extract_trace(stack[f0:f1], x, y, rap, bgi, bgo)
                    if np.all(np.isfinite(tr)) and np.max(tr) > 0:
                        self.traces_don.append(tr)
                        self.traces_acc.append(np.zeros_like(tr))
                        count += 1
                self._region_counts.append(
                    (os.path.basename(path), len(spots), count))
            n = len(self.traces_don)
            region_summary = "  |  ".join(
                f"{name}: {ntrace}" for name, _, ntrace
                in self._region_counts)
            self.lbl_tr.setText(
                f"{n} molecules pooled from "
                f"{len(self._region_stacks)} regions  [{region_summary}]")
            self.sp_mol.setRange(0, max(n - 1, 0))
            self._phys_summary = None
            self._phys_results = []
            self._trace_order = list(range(n))
            if n > 0:
                self._resort_traces()
            return

        if self.is_single:
            # Single-channel: extract from detected spots
            if len(self.spots_don) == 0:
                QMessageBox.warning(self, "!",
                                    "Detect spots first (Tab 2)"); return
            self.traces_don = []
            self.traces_acc = []
            self._trace_pair_idx = []
            for x, y in self.spots_don:
                tr = extract_trace(self.don_stack[dd[0]:dd[1]],
                                   x, y, rap, bgi, bgo)
                if np.all(np.isfinite(tr)) and np.max(tr) > 0:
                    self.traces_don.append(tr)
                    self.traces_acc.append(np.zeros_like(tr))
            self.F_DD = np.array([])
            self.F_DA = np.array([])
            self.F_AA = np.array([])
            n = len(self.traces_don)
        else:
            # Dual-channel: from colocalized pairs
            if (self.coloc_result is None
                    or len(self.coloc_result["pairs"]) == 0):
                QMessageBox.warning(self, "!",
                                    "Run coloc first (Tab 3)"); return
            aa = _parse_ranges(self.le_aa.text())
            FDD = safe_mean_frames(self.don_stack, *dd)
            FDA = safe_mean_frames(self.acc_stack, *dd)
            FAA = mean_over_ranges(self.acc_stack, aa)
            self.traces_don = []; self.traces_acc = []
            self._trace_pair_idx = []
            fdd_l, fda_l, faa_l = [], [], []
            for pi, (i_s, i_d) in enumerate(self.coloc_result["pairs"]):
                xd, yd = self.spots_don[i_s]
                xa, ya = self.spots_acc[i_d]
                fdd = aperture_intensity(FDD, xd, yd, rap, bgi, bgo)
                fda = aperture_intensity(FDA, xa, ya, rap, bgi, bgo)
                faa = aperture_intensity(FAA, xa, ya, rap, bgi, bgo)
                if all(np.isfinite(v) and v > 0
                       for v in [fdd, fda, faa]):
                    fdd_l.append(fdd)
                    fda_l.append(fda)
                    faa_l.append(faa)
                    self.traces_don.append(
                        extract_trace(self.don_stack[dd[0]:dd[1]],
                                      xd, yd, rap, bgi, bgo))
                    self.traces_acc.append(
                        extract_trace(self.acc_stack[dd[0]:dd[1]],
                                      xa, ya, rap, bgi, bgo))
                    self._trace_pair_idx.append(pi)
            self.F_DD = np.array(fdd_l)
            self.F_DA = np.array(fda_l)
            self.F_AA = np.array(faa_l)
            n = len(self.F_DD)

        self.lbl_tr.setText(f"{n} molecules extracted")
        self.sp_mol.setRange(0, max(n-1, 0))
        self._phys_summary = None; self._phys_results = []
        self._trace_order = list(range(n))
        if n > 0: self._resort_traces()

    # Bleach-class -> display colour / short label (used for trace tags + sort).
    _CLASS_STYLE = {
        "single_step": ("#1B5E20", "single-step bleach"),
        "multi_step":  ("#E65100", "multi-step bleach"),
        "no_bleach":   ("#37474F", "no bleach"),
        "short":       ("#9E9E9E", "short trace"),
    }
    _CLASS_RANK = {"single_step": 0, "multi_step": 1, "no_bleach": 2, "short": 3}

    def _ensure_phys_results(self):
        """Per-trace photophysics for all molecules (for labelling/sorting).

        Mirrors Tab 5 but runs unconditionally so traces can be classified
        without manually pressing "Analyse Photophysics" first. Reuses any
        results already computed by Tab 5.
        """
        n = len(self.traces_don)
        if self._phys_results and len(self._phys_results) == n:
            return self._phys_results
        fps = float(self.sp_fps.value())
        conv = self._adu_per_photon()
        bthresh = float(self.sp_phys_thresh.value())
        results = []
        for i, td in enumerate(self.traces_don):
            td_arr = np.asarray(td, dtype=float)
            if self.is_single:
                r = compute_single_trace_photophysics(
                    td_arr, fps=fps, adu_per_photon=conv,
                    bleach_threshold=bthresh)
            else:
                ta_arr = np.asarray(self.traces_acc[i], dtype=float)
                r = compute_trace_photophysics(
                    td_arr, ta_arr, fps=fps, adu_per_photon=conv,
                    bleach_threshold=bthresh)
            results.append(r)
        self._phys_results = results
        return results

    def _resort_traces(self):
        """Rebuild display order from the 'Sort by' selection."""
        n = len(self.traces_don)
        if n == 0:
            self._trace_order = []
            return
        mode = self.cmb_trsort.currentText()
        order = list(range(n))
        if not mode.startswith("Detection"):
            res = self._ensure_phys_results()

            def cls_rank(i):
                return self._CLASS_RANK.get(res[i].get("bleach_class", ""), 4)

            def num(i, key):
                v = res[i].get(key, np.nan)
                return v if (v is not None and np.isfinite(v)) else np.nan

            if mode.startswith("Bleach class"):
                order.sort(key=lambda i: (cls_rank(i),
                                          -np.nan_to_num(num(i, "n_photons_total"))))
            elif mode.startswith("Photon"):
                order.sort(key=lambda i: -np.nan_to_num(num(i, "n_photons_total")))
            elif mode.startswith("SNR"):
                order.sort(key=lambda i: -np.nan_to_num(num(i, "snr")))
            elif mode.startswith("Bleach time"):
                order.sort(key=lambda i: (np.isnan(num(i, "bleach_time_s")),
                                          np.nan_to_num(num(i, "bleach_time_s"),
                                                        nan=np.inf)))
        self._trace_order = order
        self.sp_mol.blockSignals(True)
        self.sp_mol.setValue(0)
        self.sp_mol.blockSignals(False)
        self._show_trace(0)

    def _trace_result(self, idx):
        """Photophysics result dict for one trace (cached or computed on demand)."""
        if (self._phys_results and idx < len(self._phys_results)
                and self._phys_results[idx].get("valid")):
            return self._phys_results[idx]
        fps = float(self.sp_fps.value())
        conv = self._adu_per_photon()
        bthresh = float(self.sp_phys_thresh.value())
        td_arr = np.asarray(self.traces_don[idx], dtype=float)
        if self.is_single:
            return compute_single_trace_photophysics(
                td_arr, fps=fps, adu_per_photon=conv, bleach_threshold=bthresh)
        ta_arr = np.asarray(self.traces_acc[idx], dtype=float)
        return compute_trace_photophysics(
            td_arr, ta_arr, fps=fps, adu_per_photon=conv,
            bleach_threshold=bthresh)

    def _plot_trace_on_ax(self, ax, idx, pos=None, compact=False):
        """Render one molecule's trace onto a matplotlib Axes.

        Shared by the interactive viewer and the PNG export so they look
        identical. Returns the title string. ``compact`` shrinks fonts/legend
        for gallery tiles.
        """
        n = len(self.traces_don)
        td = np.asarray(self.traces_don[idx], dtype=float)
        frames = np.arange(len(td))
        lw = 0.8 if compact else 1.0
        ax.plot(frames, td, color="#2E7D32", lw=lw, alpha=.85,
                label="Donor" if not self.is_single else "Intensity")
        if not self.is_single and idx < len(self.traces_acc):
            ax.plot(frames, np.asarray(self.traces_acc[idx], dtype=float),
                    color="#C62828", lw=lw, alpha=.85, label="Acceptor")
        bthresh = float(self.sp_phys_thresh.value())
        bf = detect_bleach_step(td, window=5, threshold=bthresh)
        if bf is not None:
            ax.axvline(bf, color="navy", ls="--", lw=1, alpha=.7,
                       label=f"bleach fr {bf}")
        ax.set_xlabel("Frame"); ax.set_ylabel("Intensity (ADU)")

        title = f"Molecule {idx+1}"
        if pos is not None:
            title += f"  (#{pos+1}/{n})"

        res = self._trace_result(idx)
        cls = res.get("bleach_class", "") if res.get("valid") else "invalid"
        ccolor, clabel = self._CLASS_STYLE.get(cls, ("#B71C1C", cls or "invalid"))
        ph = res.get("n_photons_total", np.nan)
        snr = res.get("snr", np.nan)
        tag = clabel
        if np.isfinite(ph):
            tag += f"\n{ph:.0f} photons"
        if np.isfinite(snr):
            tag += f"\nSNR {snr:.1f}"
        ax.text(0.99, 0.97, tag, transform=ax.transAxes, ha="right", va="top",
                fontsize=7 if compact else 8, color="white",
                bbox=dict(facecolor=ccolor, alpha=0.9, edgecolor="none", pad=3))
        title += f"  |  {clabel}"

        # Dual-channel: annotate colocalization status for this molecule
        if (not self.is_single
                and getattr(self, "_trace_pair_idx", None)
                and self.coloc_result is not None
                and idx < len(self._trace_pair_idx)):
            pi = self._trace_pair_idx[idx]
            scores = self.coloc_result.get("scores", np.array([]))
            dists  = self.coloc_result.get("distances", np.array([]))
            if pi < len(scores):
                p = float(scores[pi])
                d = float(dists[pi]) if pi < len(dists) else np.nan
                ctag = "COLOC" if p >= 0.5 else "weak"
                color = "#1B5E20" if p >= 0.5 else "#B71C1C"
                title += f"  |  {ctag}  P={p:.2f}  d={d:.2f}px"
                ax.text(0.99, 0.70, f"{ctag}\nP={p:.2f}\nd={d:.2f}px",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=7 if compact else 8, color="white",
                        bbox=dict(facecolor=color, alpha=0.85,
                                  edgecolor="none", pad=3))
        if not compact:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.set_title(title, fontsize=8 if compact else 10)
        return title

    def _show_trace(self, pos):
        n = len(self.traces_don)
        if n == 0:
            return
        if not self._trace_order or len(self._trace_order) != n:
            self._trace_order = list(range(n))
        pos = max(0, min(int(pos), n - 1))
        idx = self._trace_order[pos]
        self.mpl_tr.clear()
        ax = self.mpl_tr.fig.add_subplot(1, 1, 1)
        self._plot_trace_on_ax(ax, idx, pos=pos)
        self.mpl_tr.draw()

    # --- TAB 5: PHOTOPHYSICS ---
    def _build_tab_photophys(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Photophysics Analysis")
        cg = QGridLayout(ctrl); r = 0

        cg.addWidget(QLabel("Uses camera settings from Tab 1."),
                     r, 0, 1, 2); r += 1
        cg.addWidget(QLabel(""), r, 0); r += 1

        cg.addWidget(QLabel("Bleach step threshold (sigma):"), r, 0)
        self.sp_phys_thresh = _spin(2.5, 1.0, 10.0, 0.5, 1)
        cg.addWidget(self.sp_phys_thresh, r, 1); r += 1

        cg.addWidget(QLabel("Min SNR (pre-bleach):"), r, 0)
        self.sp_phys_snr = _spin(1.0, 0.0, 20.0, 0.5, 1)
        cg.addWidget(self.sp_phys_snr, r, 1); r += 1
        cg.addWidget(QLabel("  (0 = no filter; 1.0 recommended for real molecules)"),
                     r, 0, 1, 2); r += 1

        cg.addWidget(QLabel("Histogram bins:"), r, 0)
        self.sp_phys_bins = _spin(0, 0, 100)
        cg.addWidget(self.sp_phys_bins, r, 1); r += 1
        cg.addWidget(QLabel("  (0 = auto from molecule count)"),
                     r, 0, 1, 2); r += 1

        cg.addWidget(_btn("Analyse Photophysics", "#1A237E",
                          self._run_photophys), r, 0, 1, 2); r += 1

        self.lbl_phys = QLabel("")
        self.lbl_phys.setFont(QFont("Consolas", 9))
        self.lbl_phys.setWordWrap(True)
        cg.addWidget(self.lbl_phys, r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)

        self.mpl_phys = MplCanvas(figsize=(14, 7))
        lay.addWidget(ctrl, 1); lay.addWidget(self.mpl_phys, 3)
        return w

    def _run_photophys(self):
        if not self.traces_don:
            QMessageBox.warning(self, "!",
                                "Extract traces first (Tab 4)"); return

        fps = float(self.sp_fps.value())
        conv = self._adu_per_photon()
        bthresh = float(self.sp_phys_thresh.value())
        nbins = int(self.sp_phys_bins.value())

        results = []
        for i, td_raw in enumerate(self.traces_don):
            td_arr = np.asarray(td_raw, dtype=float)

            if self.is_single:
                r = compute_single_trace_photophysics(
                    td_arr, fps=fps, adu_per_photon=conv,
                    bleach_threshold=bthresh)
            else:
                ta_arr = np.asarray(self.traces_acc[i], dtype=float)
                r = compute_trace_photophysics(
                    td_arr, ta_arr, fps=fps, adu_per_photon=conv,
                    bleach_threshold=bthresh)
            results.append(r)

        all_valid = [r for r in results if r["valid"]]
        snr_cut = float(self.sp_phys_snr.value())
        valid = [r for r in all_valid if r["snr"] >= snr_cut]
        self._phys_results = results
        # Refresh trace viewer so class labels / sort use these results
        self._resort_traces()

        if not valid:
            self.lbl_phys.setText(
                f"No molecules passed SNR >= {snr_cut:.1f} "
                f"({len(all_valid)} valid traces total).\n"
                f"Try lowering the Min SNR threshold."); return

        snrs    = np.array([r["snr"] for r in valid])
        photons = np.array([r["n_photons_total"] for r in valid])
        btimes  = np.array([r["bleach_time_s"] for r in valid
                            if not np.isnan(r["bleach_time_s"])])
        bterrs  = np.array([r["bleach_time_err_s"] for r in valid
                            if not np.isnan(r["bleach_time_s"])])
        classes = [r["bleach_class"] for r in valid]
        blinks  = np.array([r["blink_count"] for r in valid])
        # Molecular brightness: mean pre-bleach emission rate (photons/s).
        # Unlike the photon budget this is independent of how long the molecule
        # survived, so it compares fluorophores/constructs directly.
        rates   = np.array([r.get("photon_rate_hz", np.nan) for r in valid],
                           dtype=float)
        rates   = rates[np.isfinite(rates)]

        n = len(valid)
        cam_label = "sCMOS" if conv < 10 else "EMCCD"

        # Proper uncertainties (bootstrap on median)
        snr_med, snr_ci_lo, snr_ci_hi = bootstrap_median_ci(snrs)
        snr_err = (snr_ci_hi - snr_ci_lo) / 2
        ph_med, ph_ci_lo, ph_ci_hi = bootstrap_median_ci(photons)
        ph_err = (ph_ci_hi - ph_ci_lo) / 2
        if len(rates):
            br_med, br_lo, br_hi = bootstrap_median_ci(rates)
        else:
            br_med = br_lo = br_hi = np.nan
        bleach_fit = fit_bleach_exponential(btimes) if len(btimes) >= 5 else None

        n_rejected = len(all_valid) - n
        lines = [
            f"Molecules analysed: {n} / {len(results)}  "
            f"({n_rejected} rejected SNR < {snr_cut:.1f})",
            f"Camera: {cam_label}  |  ADU/photon = {conv:.2f}",
            f"",
            f"SNR:  {snr_med:.2f} +/- {snr_err:.2f}",
            f"",
            f"Photon budget:  {ph_med:.0f} +/- {ph_err:.0f}",
            f"",
        ]
        if np.isfinite(br_med):
            chan = "donor" if self.is_single else "donor+acceptor"
            lines += [
                f"Molecular brightness ({chan}):",
                f"  {br_med:,.0f} photons/s"
                f"  (+{br_hi-br_med:,.0f}/-{br_med-br_lo:,.0f}, 95% CI)",
                f"",
            ]
        if bleach_fit:
            lines += [
                f"Bleach lifetime:  tau = "
                f"{bleach_fit['tau']:.2f} +/- {bleach_fit['tau_err']:.2f} s"
                f"  (R2={bleach_fit['r_squared']:.3f}, n={bleach_fit['n_events']})",
                f"  k_bleach = {bleach_fit['k_bleach']:.4f}"
                f" +/- {bleach_fit['k_bleach_err']:.4f} s-1",
                f"",
            ]
        elif len(btimes):
            bt_med, bt_lo, bt_hi = bootstrap_median_ci(btimes)
            bt_err = (bt_hi - bt_lo) / 2
            lines += [
                f"Bleach time:  {bt_med:.2f} +/- {bt_err:.2f} s"
                f"  (n={len(btimes)})",
                f"",
            ]
        n_ss = sum(c == "single_step" for c in classes)
        n_ms = sum(c == "multi_step"  for c in classes)
        n_nb = sum(c == "no_bleach"   for c in classes)
        n_sh = sum(c == "short"       for c in classes)
        lines += [
            f"Bleach classification:",
            f"  Single-step:  {n_ss} ({100*n_ss/n:.0f}%)",
            f"  Multi-step:   {n_ms} ({100*n_ms/n:.0f}%)",
            f"  No bleach:    {n_nb} ({100*n_nb/n:.0f}%)",
            f"  Short traces: {n_sh} ({100*n_sh/n:.0f}%)",
            f"",
            f"Blinking: {np.mean(blinks):.1f} +/- "
            f"{np.std(blinks):.1f} per molecule",
        ]
        self.lbl_phys.setText("\n".join(lines))
        self._phys_summary = {
            "snrs": snrs, "photons": photons, "rates": rates,
            "btimes": btimes, "bterrs": bterrs,
            "classes": classes, "blinks": blinks, "n": n,
            "brightness_median": br_med,
            "brightness_ci": (br_lo, br_hi),
            "bleach_fit": bleach_fit}

        # Plot — clean 2x3, table is export-only
        self.mpl_phys.clear()
        fig = self.mpl_phys.fig
        axes = fig.subplots(2, 3)

        ax = axes[0, 0]
        ax.hist(snrs, bins=_auto_bins(nbins, n, 20), color="#3949AB", alpha=0.8,
                edgecolor="white", linewidth=0.6)
        ax.axvline(np.mean(snrs), color="k", lw=1.5, ls="-",
                   label=f"mean {np.mean(snrs):.2f}")
        ax.axvline(np.median(snrs), color="#E53935", lw=1.5, ls="--",
                   label=f"median {np.median(snrs):.2f}")
        ax.set_xlabel("SNR (pre-bleach)")
        ax.set_ylabel("Count")
        ax.set_title("Signal-to-Noise Ratio")
        ax.legend(fontsize=7, frameon=False)

        ax = axes[0, 1]
        if photons.max() / max(photons.min(), 1e-9) > 10:
            log_ph = np.log10(np.clip(photons, 1, None))
            ax.hist(log_ph, bins=_auto_bins(nbins, n, 20), color="#00897B",
                    alpha=0.8, edgecolor="white", linewidth=0.6)
            ax.axvline(np.log10(np.median(photons)), color="#E53935",
                       lw=1.5, ls="--",
                       label=f"median {np.median(photons):.0f}")
            ax.set_xlabel("log\u2081\u2080 (photon budget)")
        else:
            ax.hist(photons, bins=_auto_bins(nbins, n, 20), color="#00897B",
                    alpha=0.8, edgecolor="white", linewidth=0.6)
            ax.axvline(np.median(photons), color="#E53935",
                       lw=1.5, ls="--",
                       label=f"median {np.median(photons):.0f}")
            ax.set_xlabel("Photon budget")
        ax.set_ylabel("Count"); ax.set_title("Photon Budget")
        ax.text(0.97, 0.97,
                f"{ph_med:.0f} \u00b1 {ph_err:.0f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))
        ax.legend(fontsize=7, frameon=False)

        # Molecular brightness (photons/s) — log10 histogram, matching the
        # batch analysis scripts so GUI and script figures are comparable.
        ax = axes[0, 2]
        if len(rates):
            log_br = np.log10(np.clip(rates, 1, None))
            ax.hist(log_br, bins=_auto_bins(nbins, len(rates), 20),
                    color="#6A1B9A", alpha=0.8, edgecolor="white",
                    linewidth=0.6)
            ax.axvline(np.log10(max(br_med, 1)), color="#E53935", lw=1.5,
                       ls="--", label=f"median {br_med:,.0f}")
            ax.legend(fontsize=7, frameon=False)
            ax.text(0.97, 0.97,
                    f"{br_med:,.0f} ph/s\n"
                    f"+{br_hi-br_med:,.0f}/-{br_med-br_lo:,.0f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))
        else:
            ax.text(0.5, 0.5, "no photon-rate data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
        ax.set_xlabel("log₁₀ (molecular brightness, photons/s)")
        ax.set_ylabel("Count")
        ax.set_title("Molecular Brightness")

        ax = axes[1, 0]
        if len(btimes) >= 3:
            ax.hist(btimes, bins=_auto_bins(nbins, len(btimes), 15),
                    color="#F57F17", alpha=0.8, edgecolor="white",
                    linewidth=0.6, density=True)
            if bleach_fit:
                t_plot = np.linspace(0, btimes.max() * 1.1, 200)
                tau = bleach_fit["tau"]
                ax.plot(t_plot, (1.0/tau) * np.exp(-t_plot/tau),
                        color="#C62828", lw=2,
                        label=(f"tau = {tau:.2f}"
                               f" \u00b1 {bleach_fit['tau_err']:.2f} s"))
                ax.legend(fontsize=7, frameon=False)
            else:
                tm = np.median(btimes)
                ax.axvline(tm, color="#C62828", lw=1.5, ls="--",
                           label=f"median {tm:.2f} s")
                ax.legend(fontsize=7, frameon=False)
        else:
            ax.text(0.5, 0.5,
                    f"Only {len(btimes)} bleach events\ndetected",
                    ha="center", va="center",
                    transform=ax.transAxes, fontsize=10)
        ax.set_xlabel("Time to bleach (s)")
        ax.set_ylabel("Density" if len(btimes) >= 3 else "Count")
        ax.set_title("Photobleaching Time")

        ax = axes[1, 1]
        labels_b = ["Single\nstep", "Multi\nstep",
                    "No\nbleach", "Short\ntrace"]
        counts_b = [n_ss, n_ms, n_nb, n_sh]
        colors_b = ["#2E7D32", "#F9A825", "#B71C1C", "#78909C"]
        bars = ax.bar(labels_b, counts_b, color=colors_b,
                      edgecolor="white", linewidth=0.6)
        for bar, cnt in zip(bars, counts_b):
            if cnt > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.2,
                        f"{cnt}\n({100*cnt/n:.0f}%)",
                        ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Count")
        ax.set_title("Bleach Classification")

        # Brightness vs survival — photon budget is the product of the two, so
        # this separates "bright but short-lived" from "dim but photostable".
        ax = axes[1, 2]
        pair = [(r["photon_rate_hz"], r["bleach_time_s"]) for r in valid
                if np.isfinite(r.get("photon_rate_hz", np.nan))
                and np.isfinite(r.get("bleach_time_s", np.nan))]
        if len(pair) >= 3:
            bx = np.array([p[0] for p in pair])
            by = np.array([p[1] for p in pair])
            ax.scatter(bx, by, s=18, alpha=0.55, color="#6A1B9A",
                       edgecolor="white", linewidth=0.4)
            ax.set_xscale("log")
            ax.axvline(br_med, color="#E53935", lw=1.2, ls="--")
            ax.axhline(np.median(by), color="#E53935", lw=1.2, ls="--")
            ax.text(0.97, 0.97, f"n={len(pair)}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8)
        else:
            ax.text(0.5, 0.5,
                    f"Only {len(pair)} molecules with\nbrightness + bleach time",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=10)
        ax.set_xlabel("Molecular brightness (photons/s)")
        ax.set_ylabel("Time to bleach (s)")
        ax.set_title("Brightness vs Survival")

        # Store table data for export (not shown in GUI)
        col_labels = ["Metric", "Value", "Uncertainty / Info"]
        table_rows = [
            ["Molecules analysed", str(n),
             f"{n_rejected} rejected (SNR < {snr_cut:.1f})"],
            ["Median SNR", f"{snr_med:.2f}", f"\u00b1 {snr_err:.2f}"],
            ["Median photon budget", f"{ph_med:.0f} ph",
             f"\u00b1 {ph_err:.0f} ph"],
        ]
        if np.isfinite(br_med):
            table_rows.append(
                ["Molecular brightness (median)",
                 f"{br_med:,.0f} ph/s",
                 f"+{br_hi-br_med:,.0f} / -{br_med-br_lo:,.0f}"
                 f"  (95% CI, n={len(rates)})"])
        if bleach_fit:
            table_rows += [
                ["Bleach lifetime \u03c4",
                 f"{bleach_fit['tau']:.2f} s",
                 f"\u00b1 {bleach_fit['tau_err']:.2f} s  "
                 f"(R\u00b2={bleach_fit['r_squared']:.3f}, "
                 f"n={bleach_fit['n_events']})"],
                ["k_bleach",
                 f"{bleach_fit['k_bleach']:.4f} s\u207b\u00b9",
                 f"\u00b1 {bleach_fit['k_bleach_err']:.4f} s\u207b\u00b9"],
            ]
        elif len(btimes):
            bt_med2, bt_lo2, bt_hi2 = bootstrap_median_ci(btimes)
            bt_err2 = (bt_hi2 - bt_lo2) / 2
            table_rows.append(
                ["Bleach time (median)",
                 f"{bt_med2:.2f} s",
                 f"\u00b1 {bt_err2:.2f} s  (n={len(btimes)})"])
        table_rows += [
            ["Single-step bleach", f"{n_ss}", f"{100*n_ss/n:.0f}%"],
            ["Multi-step bleach",  f"{n_ms}", f"{100*n_ms/n:.0f}%"],
            ["No bleach",          f"{n_nb}", f"{100*n_nb/n:.0f}%"],
            ["Short traces",       f"{n_sh}", f"{100*n_sh/n:.0f}%"],
            ["Mean blinks / molecule",
             f"{np.mean(blinks):.1f}", f"\u00b1 {np.std(blinks):.1f}"],
        ]
        if self._region_counts:
            table_rows.append(["── Per-region breakdown ──", "", ""])
            for rname, rspots, rtraces in self._region_counts:
                table_rows.append(
                    [f"  {rname}", f"{rtraces} molecules",
                     f"({rspots} spots detected)"])
        self._phys_table_data = (col_labels, table_rows)

        self.mpl_phys.draw()
        self.statusBar().showMessage(
            f"Photophysics: {n} molecules -- "
            f"SNR {np.mean(snrs):.2f}, "
            f"photons {np.median(photons):.0f} (median), "
            f"brightness {br_med:,.0f} ph/s")

    # --- TAB 6: FRET (sub-tabs) ---
    def _build_tab_fret(self):
        w = QWidget(); lay = QVBoxLayout(w)
        self.fret_tabs = QTabWidget()
        self.fret_tabs.addTab(self._build_subtab_raw_es(),
                              "Raw E-S")
        self.fret_tabs.addTab(self._build_subtab_corrections(),
                              "Corrections")
        self.fret_tabs.addTab(self._build_subtab_corrected_es(),
                              "Corrected E-S")
        lay.addWidget(self.fret_tabs)
        return w

    def _build_subtab_raw_es(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Raw E-S"); cg = QGridLayout(ctrl); r = 0
        self.sp_rbins = _row(cg, r, "Bins:", _spin(25, 5, 100)); r += 1
        self.chk_perframe = QCheckBox("Per-frame E-S (dense heatmap)")
        self.chk_perframe.setChecked(True)
        cg.addWidget(self.chk_perframe, r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Plot Raw E-S", "#00695C",
                          self._plot_raw_es), r, 0, 1, 2); r += 1
        self.lbl_raw = QLabel("")
        cg.addWidget(self.lbl_raw, r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_raw = MplCanvas(figsize=(10, 6))
        lay.addWidget(ctrl, 1); lay.addWidget(self.mpl_raw, 3)
        return w

    def _plot_raw_es(self):
        if len(self.F_DD) < 2:
            QMessageBox.warning(self, "!", "Extract traces first")
            return
        bins = self.sp_rbins.value()
        if (self.chk_perframe.isChecked()
                and self.coloc_result is not None):
            self.statusBar().showMessage(
                "Computing per-frame E-S...")
            QApplication.processEvents()
            dd = _parse_range(self.le_dd.text())
            aa = _parse_ranges(self.le_aa.text())
            rap = self.sp_apr.value()
            bgi = self.sp_bgi.value()
            bgo = self.sp_bgo.value()
            E, S = compute_perframe_ES(
                self.don_stack, self.acc_stack,
                self.coloc_result["pairs"],
                self.spots_don, self.spots_acc,
                dd, aa, rap, bgi, bgo)
            ok = np.isfinite(E) & np.isfinite(S)
            E, S = E[ok], S[ok]
            mode = "per-frame"
        else:
            E, S = compute_raw_ES(self.F_DD, self.F_DA, self.F_AA)
            ok = np.isfinite(E) & np.isfinite(S)
            E, S = E[ok], S[ok]
            mode = "per-molecule"

        self.lbl_raw.setText(
            f"n={len(E):,}, E*={np.median(E):.3f},"
            f" S={np.median(S):.3f}  ({mode})")
        self.mpl_raw.clear(); fig = self.mpl_raw.fig
        ax_main = fig.add_axes([0.12, 0.12, 0.55, 0.55])
        ax_top  = fig.add_axes([0.12, 0.69, 0.55, 0.20])
        ax_right= fig.add_axes([0.69, 0.12, 0.20, 0.55])
        h, xe, ye = np.histogram2d(
            E, S, bins=bins, range=[[0,1],[0,1]])
        ax_main.imshow(h.T, origin="lower", extent=[0,1,0,1],
                       cmap="inferno", aspect="auto",
                       interpolation="nearest")
        ax_main.set_xlabel("E*"); ax_main.set_ylabel("S")
        ax_top.hist(E, bins=bins, range=(0,1),
                    color="steelblue", alpha=0.8, edgecolor="none")
        ax_top.axvline(np.median(E), color="k", ls="--", lw=1,
                       label=f"E={np.median(E):.2f}")
        ax_top.set_xlim(0,1); ax_top.tick_params(labelbottom=False)
        ax_top.set_ylabel("Counts"); ax_top.legend(fontsize=7)
        ax_top.set_title(
            f"Raw E-S  |  {mode}  |  n={len(E):,}", fontsize=10)
        ax_right.hist(S, bins=bins, range=(0,1),
                      orientation="horizontal",
                      color="darkorange", alpha=0.8, edgecolor="none")
        ax_right.axhline(np.median(S), color="k", ls="--", lw=1,
                         label=f"S={np.median(S):.2f}")
        ax_right.set_ylim(0,1)
        ax_right.tick_params(labelleft=False)
        ax_right.set_xlabel("Counts"); ax_right.legend(fontsize=7)
        self.mpl_raw.canvas.draw()

    def _build_subtab_corrections(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Correction Factors")
        cg = QGridLayout(ctrl); r = 0

        cg.addWidget(QLabel(
            "Option A: Derive from two calibration samples"),
            r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Cal Sample 1 -- Donor", "#795548",
                          lambda: self._load_cal(1, "d")), r, 0)
        self.lbl_c1d = QLabel("--")
        cg.addWidget(self.lbl_c1d, r, 1); r += 1
        cg.addWidget(_btn("Cal Sample 1 -- Acceptor", "#795548",
                          lambda: self._load_cal(1, "a")), r, 0)
        self.lbl_c1a = QLabel("--")
        cg.addWidget(self.lbl_c1a, r, 1); r += 1
        cg.addWidget(QLabel("Sample 1 DD range:"), r, 0)
        self.le_c1dd = QLineEdit("50:250")
        cg.addWidget(self.le_c1dd, r, 1); r += 1
        cg.addWidget(QLabel("Sample 1 AA ranges:"), r, 0)
        self.le_c1aa = QLineEdit("0:50")
        cg.addWidget(self.le_c1aa, r, 1); r += 1
        cg.addWidget(QLabel("Sample 1 label:"), r, 0)
        self.le_c1lbl = QLineEdit("Sample 1")
        cg.addWidget(self.le_c1lbl, r, 1); r += 1

        cg.addWidget(QLabel(""), r, 0); r += 1

        cg.addWidget(_btn("Cal Sample 2 -- Donor", "#795548",
                          lambda: self._load_cal(2, "d")), r, 0)
        self.lbl_c2d = QLabel("--")
        cg.addWidget(self.lbl_c2d, r, 1); r += 1
        cg.addWidget(_btn("Cal Sample 2 -- Acceptor", "#795548",
                          lambda: self._load_cal(2, "a")), r, 0)
        self.lbl_c2a = QLabel("--")
        cg.addWidget(self.lbl_c2a, r, 1); r += 1
        cg.addWidget(QLabel("Sample 2 DD range:"), r, 0)
        self.le_c2dd = QLineEdit("75:230")
        cg.addWidget(self.le_c2dd, r, 1); r += 1
        cg.addWidget(QLabel("Sample 2 AA ranges:"), r, 0)
        self.le_c2aa = QLineEdit("0:25,230:250")
        cg.addWidget(self.le_c2aa, r, 1); r += 1
        cg.addWidget(QLabel("Sample 2 label:"), r, 0)
        self.le_c2lbl = QLineEdit("Sample 2")
        cg.addWidget(self.le_c2lbl, r, 1); r += 1

        cg.addWidget(_btn("Derive corrections from samples",
                          "#AD1457", self._derive_corr),
                     r, 0, 1, 2); r += 1

        cg.addWidget(QLabel(""), r, 0); r += 1
        cg.addWidget(QLabel("Option B: Load / enter manually"),
                     r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Load from JSON...", "#455A64",
                          self._load_corr_json), r, 0, 1, 2); r += 1

        self.sp_a = _row(cg, r, "alpha:",
                         _spin(0, 0, 1, 0.001, 4)); r += 1
        self.sp_d = _row(cg, r, "delta:",
                         _spin(0, 0, 1, 0.001, 4)); r += 1
        self.sp_g = _row(cg, r, "gamma:",
                         _spin(1, 0.01, 20, 0.01, 4)); r += 1
        self.sp_b = _row(cg, r, "beta:",
                         _spin(1, 0.01, 100, 0.01, 4)); r += 1
        cg.addWidget(_btn("Apply Manual", "#455A64",
                          self._apply_manual), r, 0, 1, 2); r += 1

        self.lbl_corr = QLabel("")
        self.lbl_corr.setFont(QFont("Consolas", 9))
        self.lbl_corr.setWordWrap(True)
        cg.addWidget(self.lbl_corr, r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Save Corrections...", "#455A64",
                          self._save_corr), r, 0, 1, 2); r += 1
        cg.setRowStretch(r+1, 1)

        self.mpl_corr = MplCanvas(figsize=(9, 6))
        lay.addWidget(ctrl, 2); lay.addWidget(self.mpl_corr, 3)
        return w

    def _load_cal(self, sample, channel):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Cal {sample} "
            f"{'donor' if channel=='d' else 'acceptor'}",
            "", "Image stacks (*.tif *.tiff *.fits *.fit *.fts)")
        if not path: return
        s = load_image(path)
        setattr(self, f"_cal{sample}_{channel}", s)
        lbl = getattr(self,
                      f"lbl_c{sample}{'d' if channel=='d' else 'a'}")
        lbl.setText(f"{os.path.basename(path)} {s.shape}")

    def _derive_corr(self):
        for attr in ["_cal1_d", "_cal1_a", "_cal2_d", "_cal2_a"]:
            if not hasattr(self, attr):
                QMessageBox.warning(self, "Missing",
                                    "Load all 4 calibration TIFFs")
                return

        self.statusBar().showMessage(
            "Processing calibration samples...")
        all_FDD, all_FDA, all_FAA, all_labels = [], [], [], []

        for idx, (le_dd, le_aa) in enumerate(
                [(self.le_c1dd, self.le_c1aa),
                 (self.le_c2dd, self.le_c2aa)], 1):
            don = getattr(self, f"_cal{idx}_d")
            acc = getattr(self, f"_cal{idx}_a")
            dd  = _parse_range(le_dd.text())
            aa  = _parse_ranges(le_aa.text())
            FDD_img = safe_mean_frames(don, *dd)
            FDA_img = safe_mean_frames(acc, *dd)
            FAA_img = mean_over_ranges(acc, aa)
            spots_d = detect_spots_simple(FDD_img, 0.05)
            spots_a = detect_spots_simple(FDA_img, 0.03)
            if self.bead_transform is not None:
                tf = self.bead_transform
            else:
                tf, _ = register_per_sample(
                    spots_d, spots_a, cutoff=5.0)
            coloc_bead = colocalize_bayesian(
                spots_d, spots_a, tf, FDD_img.shape,
                cutoff=5.0, sigma_coloc=1.0, prior=0.5)
            tf_ps, _ = register_per_sample(
                spots_d, spots_a, cutoff=5.0)
            coloc_ps = colocalize_bayesian(
                spots_d, spots_a, tf_ps, FDD_img.shape,
                cutoff=5.0, sigma_coloc=1.0, prior=0.5)
            coloc = (coloc_bead
                     if coloc_bead["observed_n"]
                        >= coloc_ps["observed_n"]
                     else coloc_ps)
            rap = (self.sp_apr.value()
                   if hasattr(self, 'sp_apr') else 2)
            sample_fdd, sample_fda, sample_faa = [], [], []
            for i_s, i_d in coloc["pairs"]:
                xd, yd = spots_d[i_s]
                xa, ya = spots_a[i_d]
                fdd = aperture_intensity(FDD_img, xd, yd, rap)
                fda = aperture_intensity(FDA_img, xa, ya, rap)
                faa = aperture_intensity(FAA_img, xa, ya, rap)
                if all(np.isfinite(v) and v > 0
                       for v in [fdd, fda, faa]):
                    sample_fdd.append(fdd)
                    sample_fda.append(fda)
                    sample_faa.append(faa)
            all_FDD.extend(sample_fdd)
            all_FDA.extend(sample_fda)
            all_FAA.extend(sample_faa)
            all_labels.extend([idx] * len(sample_fdd))

        FDD_all = np.array(all_FDD)
        FDA_all = np.array(all_FDA)
        FAA_all = np.array(all_FAA)
        labels  = np.array(all_labels)

        if len(FDD_all) < 5:
            QMessageBox.warning(
                self, "Too few",
                f"Only {len(FDD_all)} molecules"); return

        self.alpha, self.delta = estimate_alpha_delta(
            FDD_all, FDA_all, FAA_all)
        Ep, Sp, Fc = partial_correct(
            FDD_all, FDA_all, FAA_all, self.alpha, self.delta)
        self.gamma, self.beta, fit_info = estimate_gamma_beta(
            Ep, Sp)
        (self.gamma_ci, self.beta_ci,
         self.gamma_std, self.beta_std) = bootstrap_gamma_beta(
            Ep, Sp)

        for si in [1, 2]:
            mask = labels == si
            self._corr_Ep[si-1] = Ep[mask]
            self._corr_Sp[si-1] = Sp[mask]

        self._update_corr_labels()
        self.sp_a.setValue(self.alpha)
        self.sp_d.setValue(self.delta)
        self.sp_g.setValue(self.gamma)
        self.sp_b.setValue(self.beta)
        self._plot_gamma_beta_figure(Ep, Sp, fit_info, labels)
        self.statusBar().showMessage(
            f"Corrections: alpha={self.alpha:.4f} "
            f"delta={self.delta:.4f} "
            f"gamma={self.gamma:.4f} beta={self.beta:.4f}")

    def _plot_gamma_beta_figure(self, Ep, Sp, fit_info, labels):
        COLORS = {
            1: ("#AED6F1", "#2980B9"),
            2: ("#F1948A", "#C0392B"),
        }
        labels_text = {
            1: self.le_c1lbl.text() or "Sample 1",
            2: self.le_c2lbl.text() or "Sample 2",
        }
        good = ((Sp > 0.10) & (Sp < 0.98) &
                (Ep > 0.02) & (Ep < 0.98) &
                np.isfinite(Ep) & np.isfinite(Sp))
        self.mpl_corr.clear()
        ax = self.mpl_corr.fig.add_subplot(1, 1, 1)
        legend_handles = []
        for si in [1, 2]:
            mask = good & (labels == si)
            if mask.sum() == 0: continue
            Eg = Ep[mask]; inv_Sg = 1.0 / Sp[mask]
            sc_col, med_col = COLORS[si]
            name = labels_text[si]
            ax.scatter(Eg, inv_Sg, s=8, alpha=0.35, color=sc_col)
            bins_arr = np.linspace(0.0, 1.0, 20)
            bx, by = [], []
            for b0, b1 in zip(bins_arr[:-1], bins_arr[1:]):
                m = (Eg >= b0) & (Eg < b1)
                if m.sum() >= 3:
                    bx.append(np.median(Eg[m]))
                    by.append(np.median(inv_Sg[m]))
            if bx:
                med_h = ax.scatter(bx, by, s=70, color=med_col,
                                   zorder=5, linewidths=0)
                legend_handles.append((med_h, f"{name}"))

        if good.sum() >= 5:
            slope = fit_info["slope"]
            intercept = fit_info["intercept"]
            xl = np.array([0.0, 1.0])
            ax.plot(xl, slope * xl + intercept,
                    color="black", lw=2.0, zorder=4)

        eq_str = (f"1/S = {fit_info.get('slope',0):.4f} E"
                  f" + {fit_info.get('intercept',0):.4f}")
        gamma_s = (f"gamma = {self.gamma:.3f}"
                   f" +/- {self.gamma_std:.3f}")
        beta_s = (f"beta = {self.beta:.3f}"
                  f" +/- {self.beta_std:.3f}")
        box_text = f"{eq_str}\n\n{gamma_s}\n{beta_s}"
        ax.text(0.975, 0.04, box_text,
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=11, family="monospace",
                bbox=dict(boxstyle="round,pad=0.6",
                          fc="white", ec="0.5", lw=1.2))
        if legend_handles:
            ax.legend([h for h, _ in legend_handles],
                      [l for _, l in legend_handles],
                      loc="upper right", fontsize=10, frameon=True)
        ax.set_xlabel("E (after alpha/delta correction)",
                      fontsize=12)
        ax.set_ylabel("1/S", fontsize=12)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(bottom=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        self.mpl_corr.draw()

    def _apply_manual(self):
        self.alpha = self.sp_a.value()
        self.delta = self.sp_d.value()
        self.gamma = self.sp_g.value()
        self.beta  = self.sp_b.value()
        self.gamma_ci = self.beta_ci = (np.nan, np.nan)
        self.gamma_std = self.beta_std = np.nan
        self._update_corr_labels()

    def _update_corr_labels(self):
        g_ci = self.gamma_ci; b_ci = self.beta_ci
        gci = (f"95% CI [{g_ci[0]:.3f}, {g_ci[1]:.3f}]"
               if np.isfinite(g_ci[0]) else "")
        bci = (f"95% CI [{b_ci[0]:.3f}, {b_ci[1]:.3f}]"
               if np.isfinite(b_ci[0]) else "")
        gs = (f"+/- {self.gamma_std:.4f}"
              if np.isfinite(self.gamma_std) else "")
        bs = (f"+/- {self.beta_std:.4f}"
              if np.isfinite(self.beta_std) else "")
        self.lbl_corr.setText(
            f"alpha = {self.alpha:.4f}\n"
            f"delta = {self.delta:.4f}\n"
            f"gamma = {self.gamma:.4f}  {gs}  {gci}\n"
            f"beta = {self.beta:.4f}  {bs}  {bci}")

    def _load_corr_json(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Load JSON", "", "JSON (*.json)")
        if not p: return
        d = load_session(p)
        self.alpha = d.get("alpha", 0)
        self.delta = d.get("delta", 0)
        self.gamma = d.get("gamma", 1)
        self.beta  = d.get("beta", 1)
        self.gamma_ci = tuple(d.get("gamma_ci", [np.nan, np.nan]))
        self.beta_ci  = tuple(d.get("beta_ci",  [np.nan, np.nan]))
        self.gamma_std = float(d.get("gamma_std", np.nan))
        self.beta_std  = float(d.get("beta_std",  np.nan))
        self.sp_a.setValue(self.alpha)
        self.sp_d.setValue(self.delta)
        self.sp_g.setValue(self.gamma)
        self.sp_b.setValue(self.beta)
        self._update_corr_labels()

    def _save_corr(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Save", "", "JSON (*.json)")
        if p:
            save_session(p,
                alpha=self.alpha, delta=self.delta,
                gamma=self.gamma, beta=self.beta,
                gamma_ci=list(self.gamma_ci),
                beta_ci=list(self.beta_ci),
                gamma_std=self.gamma_std,
                beta_std=self.beta_std)

    def _build_subtab_corrected_es(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Corrected E-S")
        cg = QGridLayout(ctrl); r = 0
        self.sp_cbins = _row(cg, r, "Bins:",
                             _spin(25, 5, 100)); r += 1
        self.chk_perframe_corr = QCheckBox(
            "Per-frame E-S (dense heatmap)")
        self.chk_perframe_corr.setChecked(True)
        cg.addWidget(self.chk_perframe_corr, r, 0, 1, 2); r += 1
        cg.addWidget(_btn("Plot Corrected E-S", "#00695C",
                          self._plot_corr_es), r, 0, 1, 2); r += 1
        self.lbl_ces = QLabel("")
        cg.addWidget(self.lbl_ces, r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_ces = MplCanvas(figsize=(10, 6))
        lay.addWidget(ctrl, 1); lay.addWidget(self.mpl_ces, 3)
        return w

    def _plot_corr_es(self):
        if len(self.F_DD) < 2:
            QMessageBox.warning(self, "!", "Extract traces first")
            return
        bins = self.sp_cbins.value()
        if (self.chk_perframe_corr.isChecked()
                and self.coloc_result is not None):
            self.statusBar().showMessage(
                "Computing per-frame corrected E-S...")
            QApplication.processEvents()
            dd = _parse_range(self.le_dd.text())
            aa = _parse_ranges(self.le_aa.text())
            rap = self.sp_apr.value()
            bgi = self.sp_bgi.value()
            bgo = self.sp_bgo.value()
            E_all, S_all = [], []
            FAA_img = mean_over_ranges(self.acc_stack, aa)
            for i_src, i_dst in self.coloc_result["pairs"]:
                xd, yd = self.spots_don[i_src]
                xa, ya = self.spots_acc[i_dst]
                faa = aperture_intensity(
                    FAA_img, xa, ya, rap, bgi, bgo)
                if not (np.isfinite(faa) and faa > 0):
                    continue
                for f in range(dd[0], dd[1]):
                    fdd = aperture_intensity(
                        self.don_stack[f], xd, yd, rap, bgi, bgo)
                    fda = aperture_intensity(
                        self.acc_stack[f], xa, ya, rap, bgi, bgo)
                    if not (np.isfinite(fdd) and np.isfinite(fda)):
                        continue
                    fc = max(fda - self.alpha * fdd
                             - self.delta * faa, 1e-9)
                    e = fc / (self.gamma * fdd + fc)
                    s = ((self.gamma * fdd + fc)
                         / (self.gamma * fdd + fc + faa / self.beta))
                    E_all.append(e); S_all.append(s)
            E = np.array(E_all); S = np.array(S_all)
            mode = "per-frame"
        else:
            E, S, _ = fully_correct(
                self.F_DD, self.F_DA, self.F_AA,
                self.alpha, self.delta, self.gamma, self.beta)
            ok = np.isfinite(E) & np.isfinite(S)
            E, S = E[ok], S[ok]
            mode = "per-molecule"

        self.lbl_ces.setText(
            f"n={len(E):,}, E={np.median(E):.3f}, "
            f"S={np.median(S):.3f}  ({mode})")
        self.mpl_ces.clear(); fig = self.mpl_ces.fig
        ax_main = fig.add_axes([0.12, 0.12, 0.55, 0.55])
        ax_top  = fig.add_axes([0.12, 0.69, 0.55, 0.20])
        ax_right= fig.add_axes([0.69, 0.12, 0.20, 0.55])
        h, xe, ye = np.histogram2d(
            E, S, bins=bins, range=[[0,1],[0,1]])
        ax_main.imshow(h.T, origin="lower", extent=[0,1,0,1],
                       cmap="inferno", aspect="auto",
                       interpolation="nearest")
        ax_main.set_xlabel("E (corrected)")
        ax_main.set_ylabel("S (corrected)")
        ax_top.hist(E, bins=bins, range=(0,1),
                    color="steelblue", alpha=0.8, edgecolor="none")
        ax_top.axvline(np.median(E), color="k", ls="--", lw=1,
                       label=f"E={np.median(E):.2f}")
        ax_top.set_xlim(0,1)
        ax_top.tick_params(labelbottom=False)
        ax_top.set_ylabel("Counts")
        ax_top.legend(fontsize=7)
        ax_top.set_title(
            f"Corrected E-S  |  {mode}  |  n={len(E):,}",
            fontsize=10)
        ax_right.hist(S, bins=bins, range=(0,1),
                      orientation="horizontal",
                      color="darkorange", alpha=0.8,
                      edgecolor="none")
        ax_right.axhline(np.median(S), color="k", ls="--", lw=1,
                         label=f"S={np.median(S):.2f}")
        ax_right.set_ylim(0,1)
        ax_right.tick_params(labelleft=False)
        ax_right.set_xlabel("Counts")
        ax_right.legend(fontsize=7)
        self.mpl_ces.canvas.draw()

    # --- TAB 7: FILTERING ---
    def _build_tab_filter(self):
        w = QWidget(); lay = QHBoxLayout(w)
        ctrl = QGroupBox("Filters"); cg = QGridLayout(ctrl); r = 0
        self.sp_slo = _row(cg, r, "S min:",
                           _spin(0.2, 0, 1, .05, 2)); r += 1
        self.sp_shi = _row(cg, r, "S max:",
                           _spin(0.8, 0, 1, .05, 2)); r += 1
        self.sp_elo = _row(cg, r, "E min:",
                           _spin(0.0, 0, 1, .05, 2)); r += 1
        self.sp_ehi = _row(cg, r, "E max:",
                           _spin(1.0, 0, 1, .05, 2)); r += 1
        self.sp_snr_min = _row(cg, r, "SNR min (0 = off):",
                               _spin(0.0, 0.0, 50.0, 0.5, 1)); r += 1
        cg.addWidget(_btn("Apply Filters", "#37474F",
                          self._filter), r, 0, 1, 2); r += 1
        self.lbl_filt = QLabel("")
        cg.addWidget(self.lbl_filt, r, 0, 1, 2); r += 1
        cg.setRowStretch(r, 1)
        self.mpl_filt = MplCanvas(figsize=(8, 5))
        lay.addWidget(ctrl, 1); lay.addWidget(self.mpl_filt, 3)
        return w

    def _filter(self):
        if len(self.F_DD) < 2: return
        E, S, _ = fully_correct(
            self.F_DD, self.F_DA, self.F_AA,
            self.alpha, self.delta, self.gamma, self.beta)
        ok = np.isfinite(E) & np.isfinite(S)
        keep = (ok
                & (S >= self.sp_slo.value())
                & (S <= self.sp_shi.value())
                & (E >= self.sp_elo.value())
                & (E <= self.sp_ehi.value()))
        snr_min = self.sp_snr_min.value()
        if snr_min > 0 and self._phys_results:
            snrs = np.array([r.get("snr", np.nan)
                             for r in self._phys_results])
            if len(snrs) == len(keep):
                keep &= (snrs >= snr_min) | ~np.isfinite(snrs)
        self.lbl_filt.setText(
            f"Kept {keep.sum()}/{len(E)} ({keep.mean():.0%})")
        self.mpl_filt.clear()
        ax1 = self.mpl_filt.fig.add_subplot(1, 2, 1)
        ax1.scatter(E[~keep], S[~keep], s=10, alpha=.3, c="gray",
                    label="excluded")
        ax1.scatter(E[keep], S[keep], s=14, alpha=.6, c="tab:blue",
                    label="kept")
        ax1.set_xlim(-.05, 1.05); ax1.set_ylim(-.05, 1.05)
        ax1.set_xlabel("E"); ax1.set_ylabel("S")
        ax1.legend(fontsize=8)
        ax2 = self.mpl_filt.fig.add_subplot(1, 2, 2)
        if keep.sum():
            ax2.hist(E[keep], bins=25, range=(0,1), alpha=.7,
                     color="steelblue", edgecolor="white")
            ax2.axvline(np.median(E[keep]), color="k", ls="--",
                        lw=1,
                        label=f"median {np.median(E[keep]):.3f}")
            ax2.legend(fontsize=8)
        ax2.set_xlabel("E (filtered)")
        ax2.set_title(f"n={keep.sum()}")
        self.mpl_filt.draw()

    # --- TAB 8: EXPORT ---
    def _build_tab_export(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(_btn("Export All Results...", "#37474F",
                           self._export_all))
        lay.addWidget(_btn("Export Figures (300 DPI)...", "#455A64",
                           self._export_figs))
        lay.addWidget(_btn("Export Molecule CSV...", "#455A64",
                           self._export_csv))
        lay.addWidget(_btn("Export Traces (per-frame)...", "#455A64",
                           self._export_traces_btn))
        lay.addWidget(_btn("Export Key Trace PNGs...", "#455A64",
                           self._export_trace_pngs_btn))
        self.lbl_exp = QLabel("")
        lay.addWidget(self.lbl_exp); lay.addStretch()
        return w

    def _export_all(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if not d: return
        if not self.is_single:
            save_session(
                os.path.join(d, "correction_factors.json"),
                alpha=self.alpha, delta=self.delta,
                gamma=self.gamma, beta=self.beta,
                gamma_ci=list(self.gamma_ci),
                beta_ci=list(self.beta_ci),
                gamma_std=float(self.gamma_std),
                beta_std=float(self.beta_std))
        if self.bead_transform is not None:
            np.save(os.path.join(d, "transform_matrix.npy"),
                    self.bead_transform.params)
        if len(self.F_DD) and not self.is_single:
            Er, Sr = compute_raw_ES(
                self.F_DD, self.F_DA, self.F_AA)
            Ec, Sc, _ = fully_correct(
                self.F_DD, self.F_DA, self.F_AA,
                self.alpha, self.delta, self.gamma, self.beta)
            np.savetxt(
                os.path.join(d, "molecules.csv"),
                np.column_stack([self.F_DD, self.F_DA, self.F_AA,
                                 Er, Sr, Ec, Sc]),
                delimiter=",",
                header="F_DD,F_DA,F_AA,E_raw,S_raw,E_corr,S_corr",
                comments="", fmt="%.6f")
        if self.traces_don and not self._phys_results:
            self._ensure_phys_results()   # so export works without opening Tab 5
        if self._phys_results:
            import csv
            rows = []
            for i, r in enumerate(self._phys_results):
                if r.get("valid"):
                    rows.append([
                        i, r["snr"], r["snr_err"],
                        r["n_photons_total"],
                        r.get("n_photons_err", np.nan),
                        r.get("photon_rate_hz", np.nan),
                        r.get("bleach_time_s", np.nan),
                        r.get("bleach_time_err_s", np.nan),
                        r.get("bleach_class", ""),
                        r.get("blink_count", 0)])
            if rows:
                with open(os.path.join(d, "photophysics.csv"),
                          "w", newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow([
                        "mol_idx", "snr", "snr_err",
                        "n_photons_total", "n_photons_err",
                        "photon_rate_hz",
                        "bleach_time_s", "bleach_time_err_s",
                        "bleach_class", "blink_count"])
                    wr.writerows(rows)
        # Per-frame trace time series (+ class) — was previously not exported
        if self.traces_don:
            self._export_traces(d)
            self._export_trace_pngs(d)   # key trace PNGs + gallery montage
        if self.coloc_result:
            save_session(
                os.path.join(d, "colocalization.json"),
                observed_n=int(self.coloc_result["observed_n"]),
                enrichment=float(self.coloc_result["enrichment"]))
        # Save photophysics summary table as standalone PNG
        if self._phys_table_data is not None:
            col_labels, table_rows = self._phys_table_data
            import matplotlib.pyplot as plt
            nrows = len(table_rows) + 1
            tfig, tax = plt.subplots(figsize=(10, 0.38 * nrows + 0.6))
            tax.axis("off")
            tbl = tax.table(cellText=table_rows, colLabels=col_labels,
                            loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9)
            tbl.scale(1, 1.4)
            HDR = "#1A237E"
            for j in range(len(col_labels)):
                tbl[0, j].set_facecolor(HDR)
                tbl[0, j].set_text_props(color="white", fontweight="bold")
            for i in range(1, len(table_rows) + 1):
                is_sep = table_rows[i-1][0].startswith("──")
                for j in range(len(col_labels)):
                    if is_sep:
                        tbl[i, j].set_facecolor("#B0BEC5")
                        tbl[i, j].set_text_props(fontweight="bold")
                    else:
                        tbl[i, j].set_facecolor(
                            "#E8EAF6" if i % 2 == 0 else "white")
            tbl.auto_set_column_width([0, 1, 2])
            tax.set_title("Photophysics Summary", fontweight="bold",
                          fontsize=11, pad=6)
            tfig.savefig(os.path.join(d, "photophysics_table.png"),
                         dpi=300, bbox_inches="tight")
            plt.close(tfig)

        # Save all figures at 300 DPI
        canvases = [("detection", self.mpl_det),
                    ("traces", self.mpl_tr),
                    ("photophysics", self.mpl_phys)]
        if not self.is_single:
            canvases += [
                ("calibration", self.mpl_calib),
                ("colocalization", self.mpl_coloc),
                ("raw_ES", self.mpl_raw),
                ("corrections", self.mpl_corr),
                ("corrected_ES", self.mpl_ces),
                ("filtering", self.mpl_filt)]
        saved_figs = []
        for name, m in canvases:
            try:
                out = os.path.join(d, f"{name}.png")
                m.fig.savefig(out, dpi=300, bbox_inches="tight")
                saved_figs.append(name)
            except Exception:
                pass
        self.lbl_exp.setText(
            f"Exported to {d}\n"
            f"Figures: {', '.join(saved_figs)}")

    def _export_traces(self, d):
        """Write per-frame trace time series + per-trace class to disk.

        Produces a tidy ``traces.csv`` (one row per frame per molecule, with the
        molecule's bleach class/frame attached so it can be filtered/sorted) and
        ``traces.npz`` (ragged-safe object arrays) for programmatic reload.
        Returns the number of traces written, or 0 if none.
        """
        if not self.traces_don:
            return 0
        import csv
        res = self._ensure_phys_results()
        fps = float(self.sp_fps.value())
        dual = not self.is_single
        donor = [np.asarray(t, dtype=float) for t in self.traces_don]
        accept = ([np.asarray(t, dtype=float) for t in self.traces_acc]
                  if dual else [])
        classes = [res[i].get("bleach_class", "") for i in range(len(donor))]
        bframes = [res[i].get("bleach_frame") for i in range(len(donor))]

        with open(os.path.join(d, "traces.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            hdr = ["mol_idx", "frame", "time_s", "donor"]
            if dual:
                hdr.append("acceptor")
            hdr += ["bleach_class", "bleach_frame"]
            wr.writerow(hdr)
            for i, td in enumerate(donor):
                bc = classes[i]
                bfr = "" if bframes[i] is None else bframes[i]
                ta = accept[i] if dual and i < len(accept) else None
                for fr in range(len(td)):
                    row = [i, fr, f"{fr / fps:.4f}" if fps else fr,
                           f"{td[fr]:.4f}"]
                    if dual:
                        row.append(f"{ta[fr]:.4f}" if ta is not None else "")
                    row += [bc, bfr]
                    wr.writerow(row)

        np.savez(
            os.path.join(d, "traces.npz"),
            donor=np.array(donor, dtype=object),
            acceptor=np.array(accept, dtype=object) if dual else np.array([]),
            bleach_class=np.array(classes),
            bleach_frame=np.array([(-1 if b is None else b) for b in bframes]),
            fps=fps)
        return len(donor)

    def _export_traces_btn(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if not d:
            return
        if not self.traces_don:
            QMessageBox.warning(self, "!", "Extract traces first (Tab 4)")
            return
        ntr = self._export_traces(d)
        self.lbl_exp.setText(f"Exported {ntr} traces to {d}\n"
                             f"(traces.csv, traces.npz)")

    def _select_key_traces(self, per_class=4):
        """Pick representative trace indices: the best per_class molecules of
        each bleach class, ranked by SNR then photon budget. Returns a list of
        (class, idx) in class-priority order."""
        res = self._ensure_phys_results()
        by_class = {}
        for i, r in enumerate(res):
            c = r.get("bleach_class", "invalid") if r.get("valid") else "invalid"
            by_class.setdefault(c, []).append(i)

        def score(i):
            return (-np.nan_to_num(res[i].get("snr", 0) or 0),
                    -np.nan_to_num(res[i].get("n_photons_total", 0) or 0))

        selected = []
        for c in ["single_step", "multi_step", "no_bleach", "short", "invalid"]:
            for i in sorted(by_class.get(c, []), key=score)[:per_class]:
                selected.append((c, i))
        return selected

    def _export_trace_pngs(self, d, per_class=4):
        """Save PNGs of the key traces: one file per molecule plus a gallery
        montage grouped by bleach class. Returns the number of traces saved."""
        if not self.traces_don:
            return 0
        import matplotlib.pyplot as plt
        sel = self._select_key_traces(per_class)
        if not sel:
            return 0
        sub = os.path.join(d, "trace_pngs")
        os.makedirs(sub, exist_ok=True)
        for c, i in sel:
            fig, ax = plt.subplots(figsize=(7, 4))
            self._plot_trace_on_ax(ax, i)
            fig.tight_layout()
            fig.savefig(os.path.join(sub, f"{c}_mol{i+1:04d}.png"),
                        dpi=200, bbox_inches="tight")
            plt.close(fig)

        ncol = 3
        nrow = int(np.ceil(len(sel) / ncol))
        gfig, gaxes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.8 * nrow),
                                   squeeze=False)
        for ax in gaxes.flat:
            ax.axis("off")
        for k, (c, i) in enumerate(sel):
            ax = gaxes[k // ncol][k % ncol]
            ax.axis("on")
            self._plot_trace_on_ax(ax, i, compact=True)
        gfig.suptitle("Representative traces by bleach class",
                      fontweight="bold", fontsize=12)
        gfig.tight_layout(rect=[0, 0, 1, 0.97])
        gfig.savefig(os.path.join(d, "traces_gallery.png"),
                     dpi=200, bbox_inches="tight")
        plt.close(gfig)
        return len(sel)

    def _export_trace_pngs_btn(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if not d:
            return
        if not self.traces_don:
            QMessageBox.warning(self, "!", "Extract traces first (Tab 4)")
            return
        n = self._export_trace_pngs(d)
        self.lbl_exp.setText(
            f"Exported {n} key trace PNGs to {d}\n"
            f"(trace_pngs/ + traces_gallery.png)")

    def _export_figs(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if not d: return
        canvases = [("detection", self.mpl_det),
                    ("traces", self.mpl_tr),
                    ("photophysics", self.mpl_phys)]
        if not self.is_single:
            canvases += [
                ("calibration", self.mpl_calib),
                ("colocalization", self.mpl_coloc),
                ("raw_ES", self.mpl_raw),
                ("corrections", self.mpl_corr),
                ("corrected_ES", self.mpl_ces),
                ("filtering", self.mpl_filt)]
        for name, m in canvases:
            try:
                m.fig.savefig(os.path.join(d, f"{name}.png"),
                              dpi=300, bbox_inches="tight")
            except Exception:
                pass
        self.lbl_exp.setText(f"Figures saved to {d}")

    def _export_csv(self):
        if self.is_single:
            if not self._phys_results:
                QMessageBox.warning(self, "!",
                                    "Run photophysics first")
                return
            p, _ = QFileDialog.getSaveFileName(
                self, "CSV", "", "CSV (*.csv)")
            if not p: return
            import csv
            with open(p, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["mol_idx", "snr", "n_photons",
                             "bleach_time_s", "bleach_class",
                             "blink_count"])
                for i, r in enumerate(self._phys_results):
                    if r.get("valid"):
                        wr.writerow([
                            i, f"{r['snr']:.3f}",
                            f"{r['n_photons_total']:.1f}",
                            f"{r.get('bleach_time_s', np.nan):.3f}",
                            r.get("bleach_class", ""),
                            r.get("blink_count", 0)])
            return
        if len(self.F_DD) < 1: return
        p, _ = QFileDialog.getSaveFileName(
            self, "CSV", "", "CSV (*.csv)")
        if not p: return
        Er, Sr = compute_raw_ES(self.F_DD, self.F_DA, self.F_AA)
        Ec, Sc, _ = fully_correct(
            self.F_DD, self.F_DA, self.F_AA,
            self.alpha, self.delta, self.gamma, self.beta)
        np.savetxt(p,
                  np.column_stack([self.F_DD, self.F_DA, self.F_AA,
                                   Er, Sr, Ec, Sc]),
                  delimiter=",",
                  header="F_DD,F_DA,F_AA,E_raw,S_raw,E_corr,S_corr",
                  comments="", fmt="%.6f")

    # --- SESSION ---
    def _save_session(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Save Session", "", "JSON (*.json)")
        if p:
            save_session(p,
                mode=self._mode,
                don_path=self.don_path, acc_path=self.acc_path,
                dd=self.le_dd.text(), aa=self.le_aa.text(),
                alpha=self.alpha, delta=self.delta,
                gamma=self.gamma, beta=self.beta,
                gamma_std=float(self.gamma_std),
                beta_std=float(self.beta_std),
                adu_per_photon=self._adu_per_photon())

    def _load_session(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Load Session", "", "JSON (*.json)")
        if not p: return
        d = load_session(p)
        for k in ["alpha", "delta", "gamma", "beta"]:
            if k in d: setattr(self, k, d[k])
        self.gamma_std = float(d.get("gamma_std", np.nan))
        self.beta_std  = float(d.get("beta_std",  np.nan))
        if "mode" in d:
            idx = 1 if d["mode"] == "single" else 0
            self.cmb_mode.setCurrentIndex(idx)
        if "adu_per_photon" in d:
            self.sp_conv.setValue(d["adu_per_photon"])
        self._update_corr_labels()


# --- ENTRY ---

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = PyGLIMPSE()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
