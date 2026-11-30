"""jetutils -- helper functions for the hands-on "The Case of the Too-Good Tagger".

Everything the notebook needs that is not the point of the exercise lives here:

* data:     ``download``, ``load_jets``, ``Jets`` (a small container of padded particle arrays + a jet table)
* features: ``jet_features`` (high-level, for the BDT), ``particle_inputs`` (per-particle, for the network)
* plots:    ``visualize`` (event display in the (d-eta, d-phi) plane), ``plot_roc``, ``plot_confusion``, ...
* metrics:  ``evaluate``, ``rejection_at``
* torch:    ``batches``, ``fit``, ``predict``
* toolbox:  ``compare_jets``, ``compare_particles``, ``particle_table``, ``permutation_importance``,
            ``saliency``, ``occlusion``, ``attribution_summary``, ``edit_particles``
* ``unlock`` -- submit your hypothesis.

Dependencies: numpy, pandas, pyarrow, matplotlib, scikit-learn, torch (tqdm optional).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2026.11.30"

CLASS_NAMES = ["QCD", "W", "top"]
CLASS_COLORS = ["#4C72B0", "#55A868", "#C44E52"]
PARTICLE_TYPES = ["charged hadron", "neutral hadron", "photon", "electron", "muon"]
TYPE_SHORT = ["ch", "nh", "ph", "el", "mu"]
TYPE_STYLE = {  # marker, colour, filled
    0: ("o", "#1f77b4", True),
    1: ("s", "#9467bd", False),
    2: ("p", "#ff7f0e", False),
    3: ("^", "#d62728", True),
    4: ("v", "#2ca02c", True),
}

# ------------------------------------------------------------------------------------------------------------ data

BASE_URLS = [
    "https://modelscope.cn/datasets/hquphy/PKU-AI2026-collider-jets/resolve/master/",  # ModelScope (fast in China)
    "https://hqu.web.cern.ch/datasets/PKU-AI2026/",  # CERN mirror
]
if os.environ.get("JETUTILS_MIRROR"):  # e.g. a course-internal mirror: set JETUTILS_MIRROR=https://.../
    BASE_URLS.insert(0, os.environ["JETUTILS_MIRROR"].rstrip("/") + "/")

FILES = {
    # name: (size in bytes, sha256)       -- filled in by the instructor
    "jets_sim.parquet": (19418858, "6a6923a29f40b1f9183b28c4c205e0330bd32a56dbfcb144b165a027fa55f002"),
    "jets_data.parquet": (9811152, "0ead8b1599cffc910940c4c41085f5a529f887f0de3a01b9908075774e7db1f3"),
}
DATA_DIR = Path(os.environ.get("JETUTILS_DATA", "data"))


def sha256sum(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _verify(path: Path, name: str) -> bool:
    size, digest = FILES.get(name, (0, ""))
    if not path.is_file():
        return False
    if size and path.stat().st_size != size:
        return False
    return not digest or sha256sum(path) == digest


def _urlopen(req, timeout):
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        if "CERTIFICATE_VERIFY_FAILED" not in str(e):
            raise
        # typical for python.org Python on macOS ("Install Certificates.command" not run). The file is verified
        # with its SHA-256 checksum afterwards, so an unverified TLS connection is safe here.
        import ssl
        print("[jetutils] TLS certificate check failed on this Python; retrying (the checksum is still verified)")
        return urllib.request.urlopen(req, timeout=timeout, context=ssl._create_unverified_context())


def _fetch(url: str, dst: Path, timeout: float = 30.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "jetutils/" + __version__})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with _urlopen(req, timeout) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, t0, last = 0, time.time(), 0.0
        while True:
            block = r.read(1 << 18)
            if not block:
                break
            f.write(block)
            done += len(block)
            if time.time() - last > 0.5 or done == total:
                last = time.time()
                rate = done / max(last - t0, 1e-6) / 1e6
                pct = f"{100 * done / total:5.1f}%" if total else ""
                print(f"\r  {dst.name}: {done / 1e6:6.1f} MB {pct} ({rate:.1f} MB/s)   ", end="", flush=True)
    print()
    tmp.replace(dst)


def download(name: str, data_dir=None, force: bool = False) -> Path:
    """Return the local path of a data file, downloading (and checking the SHA-256) if needed.

    Looked for, in order: ``data_dir`` (default ``./data``), the current directory. If you got the files on a USB stick
    or via the course chat, just put them into ``./data/``.
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    for cand in (data_dir / name, Path(name)):
        if not force and cand.is_file():
            if _verify(cand, name):
                return cand
            print(f"[jetutils] {cand} exists but its checksum is wrong (incomplete download?): fetching it again")
    data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / name
    errors = []
    for base in BASE_URLS:
        url = base + name
        for attempt in range(2):
            try:
                print(f"[jetutils] downloading {url}")
                _fetch(url, dst)
                if _verify(dst, name):
                    return dst
                errors.append(f"{url}: checksum mismatch")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{url}: {e}")
    raise RuntimeError(
        f"could not get {name}.\n  " + "\n  ".join(errors) +
        f"\n-> Download it by hand (browser) from {BASE_URLS[-1] + name}, or copy it from a classmate / the USB stick,"
        f" into the folder {data_dir.resolve()} and run again.")


@dataclass
class Jets:
    """Jets of one file. Particle arrays are padded to ``max_particles`` (sorted by decreasing pT).

    Attributes
    ----------
    table : pandas.DataFrame   one row per jet (``jet_*`` columns and ``label``)
    pt, deta, dphi, charge, ptype : numpy arrays [N, P]  (ptype: index into PARTICLE_TYPES)
    mask : bool array [N, P]  True for real particles, False for padding
    label : int array [N]     0 = QCD, 1 = W, 2 = top
    """

    table: pd.DataFrame
    pt: np.ndarray
    deta: np.ndarray
    dphi: np.ndarray
    charge: np.ndarray
    ptype: np.ndarray
    mask: np.ndarray
    name: str = ""
    label: np.ndarray = field(init=False)

    def __post_init__(self):
        self.label = self.table["label"].to_numpy().astype(np.int64)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, idx) -> "Jets":
        """Select jets with an index array / boolean mask / slice."""
        if isinstance(idx, (int, np.integer)):
            idx = [int(idx)]
        return Jets(self.table.iloc[idx].reset_index(drop=True), self.pt[idx], self.deta[idx], self.dphi[idx],
                    self.charge[idx], self.ptype[idx], self.mask[idx], self.name)

    def __repr__(self):
        counts = ", ".join(f"{c}: {(self.label == k).sum()}" for k, c in enumerate(CLASS_NAMES))
        return f"<Jets {self.name!r}: {len(self)} jets ({counts}), up to {self.pt.shape[1]} particles each>"

    @property
    def n_particles(self) -> np.ndarray:
        return self.mask.sum(1)

    @property
    def energy(self) -> np.ndarray:
        eta = self.table["jet_eta"].to_numpy()[:, None] + self.deta
        return np.where(self.mask, self.pt * np.cosh(eta), 0.0).astype(np.float32)

    @property
    def dr(self) -> np.ndarray:
        return np.hypot(self.deta, self.dphi)

    def copy(self) -> "Jets":
        return self[np.arange(len(self))]


def _pad(col, n_jets: int, max_particles: int, dtype) -> np.ndarray:
    col = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    off = np.asarray(col.offsets, dtype=np.int64)
    val = np.asarray(col.values.to_numpy(zero_copy_only=False))
    lens = np.minimum(np.diff(off), max_particles)
    row = np.repeat(np.arange(n_jets), lens)
    start = np.cumsum(lens) - lens
    pos = np.arange(lens.sum()) - np.repeat(start, lens)
    out = np.zeros((n_jets, max_particles), dtype=dtype)
    out[row, pos] = val[off[row] + pos]
    return out


def load_jets(name_or_path: str, max_particles: int = 64, n_max: int | None = None) -> Jets:
    """Load a data file (downloading it if needed) into a :class:`Jets` object."""
    import pyarrow.parquet as pq

    path = Path(name_or_path)
    if not path.is_file():
        path = download(str(name_or_path))
    t = pq.read_table(path)
    if n_max is not None:
        t = t.slice(0, n_max)
    n = len(t)
    jet_cols = [c for c in t.column_names if not c.startswith("part_")]
    table = t.select(jet_cols).to_pandas()
    pt = _pad(t["part_pt"], n, max_particles, np.float32)
    mask = pt > 0
    flags = [_pad(t[c], n, max_particles, np.int8) for c in
             ("part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton", "part_isElectron", "part_isMuon")]
    ptype = np.argmax(np.stack(flags, -1), -1).astype(np.int8)
    return Jets(table, pt, _pad(t["part_deta"], n, max_particles, np.float32),
                _pad(t["part_dphi"], n, max_particles, np.float32), _pad(t["part_charge"], n, max_particles, np.int8),
                ptype, mask, name=path.stem)


def split(jets: Jets, fractions=(0.7, 0.1, 0.2), seed: int = 0):
    """Random split into (train, val, test)."""
    idx = np.random.default_rng(seed).permutation(len(jets))
    a = int(fractions[0] * len(jets))
    b = a + int(fractions[1] * len(jets))
    return jets[idx[:a]], jets[idx[a:b]], jets[idx[b:]]


# -------------------------------------------------------------------------------------------------------- features

JET_FEATURES = ["sdmass", "mass", "pt", "tau21", "tau32", "tau43", "n_particles", "width", "ptD", "lead_frac"]


def jet_mass(jets: Jets) -> np.ndarray:
    """Invariant mass of all (stored) particles, treated as massless."""
    eta = jets.table["jet_eta"].to_numpy()[:, None] + jets.deta
    phi = jets.table["jet_phi"].to_numpy()[:, None] + jets.dphi
    pt = np.where(jets.mask, jets.pt, 0).astype(np.float64)
    e = (pt * np.cosh(eta)).sum(1)
    px, py, pz = (pt * np.cos(phi)).sum(1), (pt * np.sin(phi)).sum(1), (pt * np.sinh(eta)).sum(1)
    return np.sqrt(np.maximum(e**2 - px**2 - py**2 - pz**2, 0))


def jet_features(jets: Jets) -> pd.DataFrame:
    """~10 classic high-level jet observables (one row per jet)."""
    t = jets.table
    pt = np.where(jets.mask, jets.pt, 0).astype(np.float64)
    spt = pt.sum(1)
    eps = 1e-8
    return pd.DataFrame({
        "sdmass": t["jet_sdmass"].to_numpy(),                         # soft-drop (groomed) jet mass [GeV]
        "mass": jet_mass(jets),                                       # plain jet mass [GeV]
        "pt": t["jet_pt"].to_numpy(),                                 # jet transverse momentum [GeV]
        "tau21": t["jet_tau2"].to_numpy() / (t["jet_tau1"].to_numpy() + eps),   # N-subjettiness ratios:
        "tau32": t["jet_tau3"].to_numpy() / (t["jet_tau2"].to_numpy() + eps),   # small tau_N/tau_(N-1) <=> N prongs
        "tau43": t["jet_tau4"].to_numpy() / (t["jet_tau3"].to_numpy() + eps),
        "n_particles": t["jet_nparticles"].to_numpy(),                # number of particles in the jet
        "width": (pt * jets.dr).sum(1) / spt,                         # pT-weighted angular width ("girth")
        "ptD": np.sqrt((pt**2).sum(1)) / spt,                         # pT dispersion
        "lead_frac": pt[:, 0] / spt,                                  # pT fraction of the hardest particle
    })


PARTICLE_FEATURES = ["log_pt", "log_e", "log_pt_rel", "log_e_rel", "deta", "dphi", "dR",
                     "charge", "is_ch_hadron", "is_nu_hadron", "is_photon", "is_electron", "is_muon"]


def particle_inputs(jets: Jets):
    """Per-particle network inputs. Returns ``X`` [N, P, 13] float32 (see PARTICLE_FEATURES) and ``mask`` [N, P]."""
    m = jets.mask
    pt = np.where(m, jets.pt, 1.0)
    e = np.where(m, jets.energy, 1.0)
    jpt = jets.table["jet_pt"].to_numpy()[:, None]
    je = jets.table["jet_energy"].to_numpy()[:, None]
    feats = [
        (np.log(pt) - 1.7) * 0.7,
        (np.log(e) - 2.0) * 0.7,
        (np.log(pt / jpt) + 4.7) * 0.7,
        (np.log(e / je) + 4.7) * 0.7,
        jets.deta * 2.5,
        jets.dphi * 2.5,
        (jets.dr - 0.2) * 4.0,
        jets.charge.astype(np.float32),
    ] + [(jets.ptype == k).astype(np.float32) for k in range(5)]
    X = np.stack(feats, -1).astype(np.float32)
    X[~m] = 0.0
    return X, m.copy()


# ------------------------------------------------------------------------------------------------------- plotting

def _plt():
    import matplotlib.pyplot as plt
    return plt


def visualize(jets: Jets, i: int = 0, ax=None, title: str | None = None, values=None, cmap: str = "coolwarm",
              vlim: float | None = None, lim: float = 0.8, size_scale: float = 1.0, legend: bool = True,
              colorbar_label: str = "attribution", circle: bool = True):
    """Event display of jet ``i`` in the (d-eta, d-phi) plane around the jet axis.

    Marker area ~ sqrt(particle pT), marker shape (and colour) = particle type. If ``values`` (one number per particle of
    this jet, e.g. a saliency map) is given, the particles are coloured by it instead.
    """
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.4))
    m = jets.mask[i]
    pt, x, y, ty = jets.pt[i][m], jets.deta[i][m], jets.dphi[i][m], jets.ptype[i][m]
    s = size_scale * (6 + 260 * np.sqrt(pt / max(pt.sum(), 1e-6)))  # area ~ sqrt(pT): soft particles stay visible
    order = np.argsort(-pt)  # big first, small on top
    sc = None
    if values is not None:
        v = np.asarray(values)[: m.sum()] if len(values) != m.sum() else np.asarray(values)
        vl = vlim or (np.abs(v).max() + 1e-12)
        for k, (mk, _, _) in TYPE_STYLE.items():
            sel = order[ty[order] == k]
            if len(sel):
                sc = ax.scatter(x[sel], y[sel], s=s[sel], c=v[sel], cmap=cmap, vmin=-vl, vmax=vl, marker=mk,
                                edgecolors="k", linewidths=0.4, alpha=0.9)
        if sc is not None:
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, label=colorbar_label)
    else:
        for k, (mk, col, filled) in TYPE_STYLE.items():
            sel = order[ty[order] == k]
            if len(sel):
                ax.scatter(x[sel], y[sel], s=s[sel], marker=mk, facecolors=col if filled else "none",
                           edgecolors=col, linewidths=1.0, alpha=0.75, label=PARTICLE_TYPES[k])
        if legend:
            ax.legend(loc="lower left", fontsize=7, markerscale=0.5, framealpha=0.6)
    if circle:
        ax.add_patch(plt.Circle((0, 0), 0.8, fill=False, ls="--", lw=0.8, color="grey"))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\Delta\eta$")
    ax.set_ylabel(r"$\Delta\phi$")
    if title is None:
        title = f"{CLASS_NAMES[jets.label[i]]} jet #{i}  ($p_T$={jets.table['jet_pt'].iloc[i]:.0f} GeV)"
    ax.set_title(title, fontsize=10)
    return ax


def show_jets(jets: Jets, n_per_class: int = 1, seed: int = 0, figsize_per=(4.2, 4.0)):
    """Display ``n_per_class`` random jets of each class (one row per class)."""
    plt = _plt()
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(n_per_class, 3, figsize=(3 * figsize_per[0], n_per_class * figsize_per[1]),
                             squeeze=False)
    for k in range(3):
        for r, i in enumerate(rng.choice(np.flatnonzero(jets.label == k), n_per_class, replace=False)):
            visualize(jets, i, ax=axes[r, k], legend=(r == 0 and k == 0))
    fig.tight_layout()
    return fig


def hist_by_class(values, labels, bins=50, range=None, xlabel="", ax=None, logy=False, density=True):
    """Overlay the distribution of ``values`` for the three classes."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 3.6))
    for k, name in enumerate(CLASS_NAMES):
        ax.hist(np.asarray(values)[labels == k], bins=bins, range=range, histtype="step", lw=1.6, density=density,
                color=CLASS_COLORS[k], label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density" if density else "jets")
    if logy:
        ax.set_yscale("log")
    ax.legend()
    return ax


# --------------------------------------------------------------------------------------------------------- metrics

def rejection_at(scores_sig, scores_bkg, eff: float = 0.5) -> float:
    """Background rejection 1/eps_B at signal efficiency ``eff`` (cut on the score)."""
    cut = np.quantile(scores_sig, 1 - eff)
    eb = np.mean(scores_bkg >= cut)
    return 1.0 / eb if eb > 0 else float("inf")


def _binary_score(probs, sig: int):
    """Score for signal class ``sig`` against QCD: p_sig / (p_sig + p_QCD)."""
    return probs[:, sig] / (probs[:, sig] + probs[:, 0] + 1e-12)


def evaluate(probs, labels, name: str = "", verbose: bool = True) -> dict:
    """Accuracy (total and per class), AUC and QCD rejection at 50% W/top efficiency."""
    from sklearn.metrics import roc_auc_score

    probs = np.asarray(probs)
    labels = np.asarray(labels)
    pred = probs.argmax(1)
    out = {"name": name, "acc": float((pred == labels).mean())}
    for k, c in enumerate(CLASS_NAMES):
        out[f"acc_{c}"] = float((pred[labels == k] == k).mean())
    for sig in (1, 2):
        sel = (labels == 0) | (labels == sig)
        s = _binary_score(probs[sel], sig)
        out[f"auc_{CLASS_NAMES[sig]}"] = float(roc_auc_score(labels[sel] == sig, s))
        out[f"rej50_{CLASS_NAMES[sig]}"] = float(rejection_at(s[labels[sel] == sig], s[labels[sel] == 0], 0.5))
    if verbose:
        nq = int((labels == 0).sum())
        rej = {c: (f"{out[f'rej50_{c}']:.0f}" if np.isfinite(out[f"rej50_{c}"]) else f">{nq}") for c in ("W", "top")}
        print(f"{name:>16s} | acc {out['acc']:.3f} (QCD {out['acc_QCD']:.3f}, W {out['acc_W']:.3f}, "
              f"top {out['acc_top']:.3f}) | AUC W/QCD {out['auc_W']:.3f}, top/QCD {out['auc_top']:.3f} | "
              f"QCD rejection @50% eff: W {rej['W']}, top {rej['top']}")
    return out


def plot_roc(results: dict, labels=None, sig: int = 2, ax=None, extra_points: dict | None = None,
             styles: dict | None = None):
    """Signal efficiency vs QCD rejection (log scale) for ``{name: probs}`` (probs [N, 3] or a 1-d score).

    A value can also be a tuple ``(probs, labels)`` to compare samples with different labels (e.g. sim vs data).
    ``styles``: optional ``{name: matplotlib format string}``, e.g. ``{"BDT data": "C0--"}``.
    """
    plt = _plt()
    from sklearn.metrics import roc_curve

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.2))
    for name, val in results.items():
        probs, lab = val if isinstance(val, tuple) else (val, labels)
        probs, lab = np.asarray(probs), np.asarray(lab)
        sel = (lab == 0) | (lab == sig)
        s = _binary_score(probs, sig) if probs.ndim == 2 else probs
        fpr, tpr, _ = roc_curve(lab[sel] == sig, s[sel])
        ok = fpr > 0
        ax.plot(tpr[ok], 1 / fpr[ok], *([styles[name]] if styles and name in styles else []), label=name)
    for name, (e_s, e_b) in (extra_points or {}).items():
        ax.plot(e_s, 1 / e_b, "k*", ms=12, label=name)
    ax.set_yscale("log")
    ax.set_xlabel(f"{CLASS_NAMES[sig]} efficiency (signal kept)")
    ax.set_ylabel("QCD rejection = 1 / (QCD kept)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title(f"{CLASS_NAMES[sig]} vs QCD")
    return ax


def plot_confusion(probs, labels, ax=None, title: str = ""):
    """Row-normalised confusion matrix (rows: true class, columns: predicted class)."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(3.8, 3.4))
    pred = np.asarray(probs).argmax(1)
    cm = np.zeros((3, 3))
    for t in range(3):
        for p in range(3):
            cm[t, p] = np.mean(pred[labels == t] == p)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for t in range(3):
        for p in range(3):
            ax.text(p, t, f"{cm[t, p]:.2f}", ha="center", va="center", color="white" if cm[t, p] > 0.5 else "black")
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    return cm


# ----------------------------------------------------------------------------------------------------------- torch

def set_threads(n: int = 4):
    import torch
    torch.set_num_threads(n)
    return torch.get_num_threads()


def batches(*arrays, batch_size: int = 256, shuffle: bool = False, seed: int | None = None):
    """Yield mini-batches (as torch tensors) of equally long arrays."""
    import torch
    n = len(arrays[0])
    idx = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    tens = [torch.as_tensor(a) for a in arrays]
    for s in range(0, n, batch_size):
        b = torch.as_tensor(idx[s:s + batch_size])
        yield tuple(t[b] for t in tens)


def predict(model, X, mask, batch_size: int = 2048) -> np.ndarray:
    """Class probabilities [N, 3] of a torch model ``model(x, mask) -> logits``."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for xb, mb in batches(X, mask, batch_size=batch_size):
            out.append(torch.softmax(model(xb, mb), -1).numpy())
    return np.concatenate(out)


def fit(model, X, mask, y, X_val=None, mask_val=None, y_val=None, epochs: int = 10, batch_size: int = 256,
        lr: float = 3e-3, seed: int = 0, max_minutes: float | None = None, verbose: bool = True):
    """A standard training loop (AdamW + one-cycle schedule). Returns the history (list of dicts)."""
    import torch
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(X) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    loss_fn = torch.nn.CrossEntropyLoss()
    hist, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, mb, yb in batches(X, mask, y, batch_size=batch_size, shuffle=True, seed=seed * 1000 + ep):
            loss = loss_fn(model(xb, mb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        h = {"epoch": ep + 1, "loss": tot / n, "time_s": time.time() - t0}
        if X_val is not None:
            h["val_acc"] = float((predict(model, X_val, mask_val).argmax(1) == y_val).mean())
        hist.append(h)
        if verbose:
            va = f"  val acc {h['val_acc']:.3f}" if "val_acc" in h else ""
            print(f"epoch {ep + 1:2d}/{epochs}  loss {h['loss']:.4f}{va}  [{h['time_s']:.0f} s]", flush=True)
        if max_minutes and time.time() - t0 > 60 * max_minutes and ep + 1 < epochs:
            print(f"(stopping early: time budget of {max_minutes} min reached)")
            break
    return hist


def check_model(model_cls, n_features: int = len(PARTICLE_FEATURES)):
    """Quick sanity checks of a particle network class: output shape, padding ignored, permutation invariant."""
    import torch
    torch.manual_seed(0)
    model = model_cls(n_features).eval()
    x = torch.randn(5, 10, n_features)
    m = torch.ones(5, 10, dtype=torch.bool)
    m[:, 7:] = False
    with torch.no_grad():
        out = model(x, m)
        ok_shape = tuple(out.shape) == (5, 3)
        x2 = x.clone()
        x2[:, 7:] = 99.0  # garbage in the padded slots
        ok_pad = torch.allclose(model(x2, m), out, atol=1e-5)
        perm = torch.randperm(7).tolist() + [7, 8, 9]
        ok_perm = torch.allclose(model(x[:, perm], m[:, perm]), out, atol=1e-5)
    nparam = sum(p.numel() for p in model.parameters())
    for ok, what in ((ok_shape, f"output shape (5, 3): got {tuple(out.shape)}"),
                     (ok_pad, "padded particles are ignored (use the mask!)"),
                     (ok_perm, "permutation invariant")):
        print(("  OK   " if ok else "  FAIL ") + what)
    print(f"  {nparam} trainable parameters")
    return ok_shape and ok_pad and ok_perm


# --------------------------------------------------------------------------------------------- detective toolbox

def particle_table(jets: Jets, max_jets: int | None = 20000) -> pd.DataFrame:
    """One row per particle: jet index, true class, pt, deta, dphi, dR, charge, type."""
    J = jets if max_jets is None or len(jets) <= max_jets else jets[np.arange(max_jets)]
    jj, pp = np.nonzero(J.mask)
    return pd.DataFrame({
        "jet": jj, "cls": np.array(CLASS_NAMES)[J.label[jj]], "pt": J.pt[jj, pp], "deta": J.deta[jj, pp],
        "dphi": J.dphi[jj, pp], "dR": J.dr[jj, pp], "charge": J.charge[jj, pp],
        "type": np.array(PARTICLE_TYPES)[J.ptype[jj, pp]], "rank": pp,
    })


def _overlay(ax, a, b, bins, names, logy, density=True):
    for v, nm, st in ((a, names[0], "-"), (b, names[1], "--")):
        ax.hist(v, bins=bins, histtype="step", lw=1.6, ls=st, density=density, label=f"{nm} ({len(v)})")
    if logy:
        ax.set_yscale("log")


def compare_jets(sim: Jets, data: Jets, feature: str, bins=40, range=None, logy: bool = False,
                 names=("sim", "data")):
    """Compare one jet-level quantity between two samples, separately for each class.

    ``feature``: a column of ``jet_features`` (e.g. "n_particles", "sdmass", "tau32") or a function ``f(jets) -> [N]``
    (e.g. ``lambda J: count(J, ptype="photon")``).
    """
    plt = _plt()
    va = feature(sim) if callable(feature) else jet_features(sim)[feature].to_numpy()
    vb = feature(data) if callable(feature) else jet_features(data)[feature].to_numpy()
    if range is None:
        lo, hi = np.percentile(np.concatenate([va, vb]), [0.5, 99.5])
        range = (lo, hi + 1e-9)
    if isinstance(bins, int):
        bins = np.linspace(*range, bins + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    fname = getattr(feature, "__name__", str(feature)) if callable(feature) else feature
    for k, ax in enumerate(axes):
        _overlay(ax, va[sim.label == k], vb[data.label == k], bins, names, logy)
        ax.set_title(f"{CLASS_NAMES[k]}: mean {names[0]} {va[sim.label == k].mean():.3g}"
                     f" vs {names[1]} {vb[data.label == k].mean():.3g}", fontsize=9)
        ax.set_xlabel(fname)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _select(jets: Jets, ptype=None, pt_min=None, pt_max=None, charged=None) -> np.ndarray:
    sel = jets.mask.copy()
    if ptype is not None:
        types = [ptype] if isinstance(ptype, (str, int)) else list(ptype)
        types = [PARTICLE_TYPES.index(t) if isinstance(t, str) else t for t in types]
        sel &= np.isin(jets.ptype, types)
    if pt_min is not None:
        sel &= jets.pt >= pt_min
    if pt_max is not None:
        sel &= jets.pt < pt_max
    if charged is not None:
        sel &= (jets.charge != 0) == bool(charged)
    return sel


def count(jets: Jets, ptype=None, pt_min=None, pt_max=None, charged=None) -> np.ndarray:
    """Number of particles per jet passing a selection, e.g. ``count(J, ptype="photon", pt_min=5)``."""
    return _select(jets, ptype, pt_min, pt_max, charged).sum(1)


def compare_particles(sim: Jets, data: Jets, var: str = "pt", ptype=None, pt_min=None, pt_max=None, charged=None,
                      bins=40, range=None, logx: bool | None = None, logy: bool = True, names=("sim", "data"),
                      per_jet: bool = True):
    """Compare a per-particle quantity between two samples, per class, for a selection of particles.

    var: "pt", "deta", "dphi", "dR" or "rank" (position in the pT-ordered list).
    per_jet=True normalises the histograms to "particles per jet" (so the area = mean multiplicity);
    per_jet=False normalises to unit area (shape only).
    """
    plt = _plt()
    getter = {"pt": lambda J: J.pt, "deta": lambda J: J.deta, "dphi": lambda J: J.dphi, "dR": lambda J: J.dr,
              "rank": lambda J: np.broadcast_to(np.arange(J.pt.shape[1]), J.pt.shape)}[var]
    logx = (var == "pt") if logx is None else logx
    sa, sb = _select(sim, ptype, pt_min, pt_max, charged), _select(data, ptype, pt_min, pt_max, charged)
    va, vb = getter(sim), getter(data)
    if range is None:
        both = np.concatenate([va[sa], vb[sb]])
        range = (max(both.min(), 1e-2), both.max()) if logx else tuple(np.percentile(both, [0.2, 99.8]))
    edges = np.geomspace(*range, bins + 1) if logx else np.linspace(*range, bins + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for k, ax in enumerate(axes):
        ra, rb = sa & (sim.label == k)[:, None], sb & (data.label == k)[:, None]
        na, nb = max((sim.label == k).sum(), 1), max((data.label == k).sum(), 1)
        for v, r, nj, nm, st in ((va, ra, na, names[0], "-"), (vb, rb, nb, names[1], "--")):
            w = np.full(r.sum(), 1.0 / nj) if per_jet else None
            ax.hist(v[r], bins=edges, weights=w, histtype="step", lw=1.6, ls=st, density=not per_jet,
                    label=f"{nm}: {r.sum() / nj:.1f} / jet")
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(var + (" [GeV]" if var == "pt" else ""))
        ax.set_ylabel("particles per jet per bin" if per_jet else "density")
        sel_txt = ", ".join(s for s in (f"type={ptype}" if ptype is not None else "",
                                         f"charged={charged}" if charged is not None else "",
                                         f"pt>={pt_min}" if pt_min is not None else "",
                                         f"pt<{pt_max}" if pt_max is not None else "") if s)
        ax.set_title(f"{CLASS_NAMES[k]}  {sel_txt}", fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def permutation_importance(model, X, mask, y, feature_names=PARTICLE_FEATURES, groups: dict | None = None,
                           n_jets: int = 6000, seed: int = 0, verbose: bool = True) -> pd.Series:
    """Accuracy drop when one input feature (or a group of features) is shuffled among all real particles."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))[:n_jets]
    X, mask, y = X[idx], mask[idx], y[idx]
    base = (predict(model, X, mask).argmax(1) == y).mean()
    groups = groups or {f: [f] for f in feature_names}
    out = {}
    jj, pp = np.nonzero(mask)
    for gname, feats in groups.items():
        Xp = X.copy()
        perm = rng.permutation(len(jj))
        for f in feats:
            k = feature_names.index(f)
            Xp[jj, pp, k] = X[jj[perm], pp[perm], k]
        out[gname] = base - (predict(model, Xp, mask).argmax(1) == y).mean()
    s = pd.Series(out).sort_values(ascending=False)
    if verbose:
        print(f"baseline accuracy {base:.3f}; accuracy drop when shuffling:")
    return s


def _score_fn(logits, target):
    import torch
    return torch.log_softmax(logits, -1)[:, target]


def saliency(model, X, mask, target: int = 0, times_input: bool = True) -> np.ndarray:
    """Per-particle attribution [N, P]: gradient of log p(target) w.r.t. the inputs (times the input), summed over
    the features. Positive = this particle pushes the jet towards ``target``."""
    import torch
    model.eval()
    out = []
    for xb, mb in batches(X, mask, batch_size=1024):
        xb = xb.clone().requires_grad_(True)
        score = _score_fn(model(xb, mb), target).sum()
        (g,) = torch.autograd.grad(score, xb)
        a = (g * xb) if times_input else g.abs()
        out.append((a.sum(-1) * mb).detach().numpy())
    return np.concatenate(out)


def occlusion(model, X, mask, target: int = 0, max_jets: int = 2000) -> np.ndarray:
    """Per-particle attribution [N, P]: change of log p(target) when the particle is removed (masked out).
    Positive = removing the particle LOWERS p(target), i.e. the particle supports ``target``."""
    import torch
    X, mask = X[:max_jets], mask[:max_jets]
    base = np.log(predict(model, X, mask)[:, target] + 1e-12)
    out = np.zeros(mask.shape, dtype=np.float32)
    for p in range(mask.shape[1]):
        has = mask[:, p]
        if not has.any():
            break
        m2 = mask[has].copy()
        m2[:, p] = False
        out[has, p] = base[has] - np.log(predict(model, X[has], m2)[:, target] + 1e-12)
    return out


def attribution_summary(jets: Jets, attr: np.ndarray, by: str = "type", pt_bins=(0, 1, 2, 5, 10, 20, 1e9),
                        normalise: str = "per_jet") -> pd.DataFrame:
    """Aggregate a per-particle attribution [N, P] by particle type or pT bin, per class.

    normalise="per_jet": summed attribution per jet (how much this group of particles moves the score, on average);
    normalise="per_particle": mean attribution of one particle of the group.
    """
    n = len(attr)
    J = jets[np.arange(n)] if len(jets) != n else jets
    jj, pp = np.nonzero(J.mask)
    a = attr[jj, pp]
    if by == "type":
        g = np.array(PARTICLE_TYPES)[J.ptype[jj, pp]]
    elif by == "pt":
        labels = [f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}" for lo, hi in zip(pt_bins[:-1], pt_bins[1:])]
        g = np.array(labels)[np.clip(np.digitize(J.pt[jj, pp], pt_bins) - 1, 0, len(labels) - 1)]
    elif by == "type_pt":
        labels = [f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}" for lo, hi in zip(pt_bins[:-1], pt_bins[1:])]
        b = np.array(labels)[np.clip(np.digitize(J.pt[jj, pp], pt_bins) - 1, 0, len(labels) - 1)]
        g = np.char.add(np.char.add(np.array(TYPE_SHORT)[J.ptype[jj, pp]], " pT "), b)
    else:
        raise ValueError("by must be 'type', 'pt' or 'type_pt'")
    df = pd.DataFrame({"cls": np.array(CLASS_NAMES)[J.label[jj]], "group": g, "a": a})
    if normalise == "per_jet":
        njets = pd.Series({c: (J.label == k).sum() for k, c in enumerate(CLASS_NAMES)})
        tab = df.groupby(["group", "cls"])["a"].sum().unstack("cls") / njets
    else:
        tab = df.groupby(["group", "cls"])["a"].mean().unstack("cls")
    # natural order (types as in PARTICLE_TYPES, pT bins ascending); drop groups with (almost) no particles
    counts = df.groupby("group").size()
    keep = counts[counts >= max(5, 0.002 * len(df))].index
    order = {name: i for i, name in enumerate(
        [t for t in PARTICLE_TYPES] + [f"{s} pT {b}" for s in TYPE_SHORT for b in _bin_labels(pt_bins)]
        + _bin_labels(pt_bins))}
    tab = tab.loc[sorted(keep, key=lambda x: order.get(x, 999), reverse=True)]
    return tab.reindex(columns=[c for c in CLASS_NAMES if c in tab.columns])


def _bin_labels(pt_bins):
    return [f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}" for lo, hi in zip(pt_bins[:-1], pt_bins[1:])]


def edit_particles(jets: Jets, remove=None, set_type=None, scale_pt=None) -> Jets:
    """Counterfactual jets. Each argument is a function ``f(J) -> bool [N, P]`` selecting particles.

    remove:    drop the selected particles
    set_type:  (selector, new_type)  -- e.g. turn photons into neutral hadrons
    scale_pt:  (selector, factor)    -- rescale the pT of the selected particles
    Example:   edit_particles(J, remove=lambda J: J.pt < 2)  (all particles below 2 GeV removed)
    """
    J = jets.copy()
    if scale_pt is not None:
        sel, f = scale_pt
        s = sel(J) & J.mask
        J.pt = np.where(s, J.pt * f, J.pt).astype(np.float32)
    if set_type is not None:
        sel, t = set_type
        t = PARTICLE_TYPES.index(t) if isinstance(t, str) else t
        s = sel(J) & J.mask
        J.ptype = np.where(s, t, J.ptype).astype(np.int8)
        J.charge = np.where(s & np.isin(t, [1, 2]), 0, J.charge).astype(np.int8)
    if remove is not None:
        keep = J.mask & ~remove(J)
        # re-pack (keep pT ordering, padding at the end)
        order = np.argsort(~keep, axis=1, kind="stable")
        for a in ("pt", "deta", "dphi", "charge", "ptype"):
            arr = np.take_along_axis(getattr(J, a), order, 1)
            setattr(J, a, np.where(np.take_along_axis(keep, order, 1), arr, 0).astype(arr.dtype))
        J.mask = np.take_along_axis(keep, order, 1)
        J.table = J.table.copy()
        J.table["jet_nparticles"] = J.mask.sum(1)
    return J


def irc_split(jets: Jets, which: int = 0, frac: float = 0.5) -> Jets:
    """Collinear split: replace particle ``which`` of every jet by two particles at the same position carrying
    ``frac`` and ``1 - frac`` of its pT (the last particle slot is dropped to make room). An IRC-safe tagger
    should not care."""
    J = jets.copy()
    P = J.pt.shape[1]

    def ins(a):
        return np.concatenate([a[:, :which + 1], a[:, which:which + 1], a[:, which + 1:P - 1]], 1)

    for a in ("pt", "deta", "dphi", "charge", "ptype", "mask"):
        setattr(J, a, ins(getattr(J, a)).copy())
    J.pt[:, which] = jets.pt[:, which] * frac
    J.pt[:, which + 1] = jets.pt[:, which] * (1 - frac)
    return J


def pair_logm2(x, mask):
    """Pairwise log m_ij^2 ~ log(2 pT_i pT_j (cosh d_eta_ij - cos d_phi_ij)) computed from the network inputs ``x``
    [B, P, F] of :func:`particle_inputs` (log_pt is feature 0, deta 4, dphi 5). Returns [B, P, P], 0 for padding."""
    import torch
    pt = torch.exp(x[..., 0] / 0.7 + 1.7)
    eta, phi = x[..., 4] / 2.5, x[..., 5] / 2.5
    de = eta[:, :, None] - eta[:, None, :]
    dp = phi[:, :, None] - phi[:, None, :]
    m2 = 2 * pt[:, :, None] * pt[:, None, :] * (torch.cosh(de) - torch.cos(dp))
    pair = mask[:, :, None] & mask[:, None, :]
    return torch.where(pair, torch.log(m2 + 1e-4), torch.zeros_like(m2))


def jet_summary(a: Jets, b: Jets, names=("sim", "data"), features=None) -> pd.DataFrame:
    """Mean of every high-level jet feature, per class, for two samples side by side (+ relative difference)."""
    fa, fb = jet_features(a), jet_features(b)
    features = features or list(fa.columns)
    rows = {}
    for k, c in enumerate(CLASS_NAMES):
        for f in features:
            ma, mb = fa[f][a.label == k].mean(), fb[f][b.label == k].mean()
            rows[(c, f)] = {names[0]: ma, names[1]: mb, "diff %": 100 * (mb - ma) / (abs(ma) + 1e-12)}
    return pd.DataFrame(rows).T.round(3)


class Timer:
    """``with Timer("training"): ...`` prints the wall-clock time of the block."""

    def __init__(self, what: str = ""):
        self.what = what

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.dt = time.time() - self.t0
        print(f"[{self.what or 'done'}: {self.dt:.1f} s]")


# ---------------------------------------------------------------------------------------------------------- rescue

_RESCUE = {
    "DeepSets": """class DeepSets(nn.Module):
    def __init__(self, n_features, n_classes=3, hidden=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x, mask):
        h = self.phi(x)                        # [B, P, hidden]
        h = h * mask.unsqueeze(-1)             # padded particles contribute 0
        z = h.sum(dim=1) / 32.0                # [B, hidden]  permutation-invariant pooling
        return self.rho(z)                     # [B, n_classes] logits
""",
    "train_model": """def train_model(model, X, mask, y, X_val, mask_val, y_val, epochs=10, batch_size=256, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_steps = epochs * math.ceil(len(X) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.2)
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, mb, yb in ju.batches(X, mask, y, batch_size=batch_size, shuffle=True, seed=epoch):
            logits = model(xb, mb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
        val_acc = (ju.predict(model, X_val, mask_val).argmax(1) == y_val).mean()
        print(f"epoch {epoch + 1:2d}  loss {total / len(X):.4f}  val acc {val_acc:.3f}  [{time.time() - t0:.0f} s]")
""",
}


def rescue(name: str, show: bool = True):
    """Return a working version of a ✏️ cell of section 2 ("DeepSets" or "train_model") and print its code.

    Usage:  DeepSets = ju.rescue("DeepSets");   train_model = ju.rescue("train_model")
    """
    import math as _math
    import torch
    from torch import nn
    if name not in _RESCUE:
        raise ValueError(f"rescue() knows {sorted(_RESCUE)}, not {name!r}")
    src = _RESCUE[name]
    ns = {"torch": torch, "nn": nn, "math": _math, "time": time, "ju": sys.modules[__name__]}
    exec(compile(src, f"<rescue {name}>", "exec"), ns)
    if show:
        print("🛟 rescue: this is the code you were writing; compare it with your own attempt.\n")
        print(src)
    return ns[name]


# ---------------------------------------------------------------------------------------------------------- unlock
# The answer is not stored here: only salted hashes of keywords. The reward is encrypted with a key that is derived
# from the keywords of a correct hypothesis. (Yes, you could brute-force it. Detective work is more fun.)

_LOCK = (
    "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"
)
_state = {"tries": 0}


def _tokens(text: str):
    text = unicodedata.normalize("NFKC", text).lower()
    toks = re.findall(r"[a-z0-9]+|[㐀-鿿]", text)
    return [t[:-1] if len(t) > 3 and t.endswith("s") and t.isalpha() else t for t in toks]


def _norm_tokens(text: str):
    toks = _tokens(text)
    grams = set()
    for n in range(1, 7):
        for i in range(len(toks) - n + 1):
            g = toks[i:i + n]
            grams.add(" ".join(g))
            grams.add("".join(g))
    return grams


def _h(salt: bytes, s: str, tag: bytes = b"h") -> bytes:
    return hashlib.pbkdf2_hmac("sha256", tag + s.encode(), salt, 2000)


def _xor(data: bytes, key: bytes) -> bytes:
    stream = b"".join(hashlib.sha256(key + i.to_bytes(4, "big")).digest() for i in range(len(data) // 32 + 1))
    return bytes(a ^ b for a, b in zip(data, stream))


def _lock():
    return json.loads(zlib.decompress(base64.b64decode(_LOCK)))


def unlock(hypothesis: str, show: bool = True):
    """Submit your hypothesis (in words, English or Chinese) for what went wrong. Returns True if the case is solved."""
    if not _LOCK:
        print("unlock() is not configured in this copy of jetutils.")
        return False
    L = _lock()
    salt = base64.b64decode(L["salt"])
    grams = _norm_tokens(hypothesis)
    found = {}
    for g in grams:
        hg = _h(salt, g).hex()[:24]
        for gname, table in L["groups"].items():
            if hg in table and gname not in found:
                found[gname] = bytes(a ^ b for a, b in zip(base64.b64decode(table[hg]), _h(salt, g, b"k")[:16]))
    _state["tries"] += 1
    names = sorted(L["groups"])
    if all(n in found for n in names):
        key = hashlib.sha256(b"".join(found[n] for n in names)).digest()
        if hashlib.sha256(key).hexdigest()[:16] == L["check"]:
            payload = json.loads(zlib.decompress(_xor(base64.b64decode(L["payload"]), key)))
            print(payload["message"])
            if show:
                _reward(payload)
            return True
    hints = json.loads(zlib.decompress(_xor(base64.b64decode(L["hints"]), salt)))
    key = "".join(n for n in names if n in found) or "-"
    print("Not quite yet. " + hints["partial"].get(key, hints["partial"]["-"]))
    level = min(_state["tries"], len(hints["general"])) - 1
    print("Hint: " + hints["general"][level])
    return False


def _reward(payload):
    plt = _plt()
    p = payload["jet"]
    n = len(p["pt"])
    tab = pd.DataFrame({"jet_pt": [sum(p["pt"])], "jet_eta": [0.0], "jet_phi": [0.0],
                        "jet_energy": [sum(p["pt"])], "jet_nparticles": [n], "label": [0]})
    J = Jets(tab, np.array([p["pt"]], np.float32), np.array([p["deta"]], np.float32),
             np.array([p["dphi"]], np.float32), np.zeros((1, n), np.int8), np.array([p["ptype"]], np.int8),
             np.ones((1, n), bool), name="reward")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    fig.patch.set_facecolor("#0b0b1e")
    ax.set_facecolor("#0b0b1e")
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("pku", ["#94070a", "#e03a3e", "#ff9f1c", "#ffd166"])
    visualize(J, 0, ax=ax, values=np.array(p["value"]), cmap=cmap, vlim=1.0, lim=1.0, size_scale=1.6,
              title=payload["title"], colorbar_label="")
    fig.axes[-1].remove()
    ax.title.set_color("white")
    for s in ax.spines.values():
        s.set_color("#555")
    ax.tick_params(colors="#aaa")
    ax.xaxis.label.set_color("#ccc")
    ax.yaxis.label.set_color("#ccc")
    plt.show()
