"""A self-contained interactive 3D viewer for ensembles, with an optional linked plot."""
from __future__ import annotations

import html as _html
import json
import os
import tempfile
from importlib import resources

import numpy as np

import dynome as dn

STYLES = ("auto", "cartoon", "stick", "sphere", "line")
COLORS = ("auto", "spectrum", "chain", "element")
MAX_ATOM_FRAMES = 300_000          # about 25 MB of embedded coordinates


class ViewError(ValueError):
    """The view cannot be built as asked; the message says why."""


def _asset(name: str) -> str:
    return resources.files("dynome_view").joinpath(name).read_text(encoding="utf-8")


def _pdb_text(ens, bfactors) -> str:
    handle, path = tempfile.mkstemp(suffix=".pdb")
    os.close(handle)
    try:
        ens.save(path, bfactors=bfactors)
        with open(path) as fh:
            return fh.read()
    finally:
        os.remove(path)


def _per_atom(ens, values, what):
    """Per-atom numbers from a per-atom or per-residue array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape == (ens.n_atoms,):
        out = arr
    elif arr.shape == (ens.n_residues,):
        out = arr[ens.topology.atom_residue]
    else:
        raise ViewError(f"{what} must have one value per atom ({ens.n_atoms}) or per residue "
                        f"({ens.n_residues}); got shape {arr.shape}")
    if not np.isfinite(out).all():
        raise ViewError(f"{what} contains NaN or infinite values")
    return out


class View:
    """An interactive view. Displays itself in notebooks; ``save`` writes a standalone page."""

    def __init__(self, html: str, width: int, height: int, info: dict):
        self.html = html
        self.width, self.height = width, height
        self.info = info

    def save(self, path) -> str:
        """Write a single HTML file that opens in any browser, with no internet needed."""
        path = os.fspath(path)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.html)
        return path

    def _repr_html_(self) -> str:
        return (f'<iframe srcdoc="{_html.escape(self.html, quote=True)}" '
                f'width="{self.width + 24}" height="{self.total_height + 24}" '
                'style="border:1px solid #d0d4da;border-radius:6px" '
                f'title="{_html.escape(self.info["title"], quote=True)}"></iframe>')

    @property
    def total_height(self) -> int:
        return self.height + 56 + (190 if self.info["has_plot"] else 0)

    def __repr__(self) -> str:
        i = self.info
        return (f"<dynome_view.View: {i['frames_shown']} of {i['frames_total']} frames, "
                f"{i['atoms_shown']} atoms, style {i['style']}, {len(self.html) / 1e6:.1f} MB>")


def view(ens, selection: str | None = None, frames=None, max_frames: int = 200,
         style: str = "auto", color="auto", color_range=None, gradient: str = "roygb",
         values=None, value_label: str = "value", scatter=None,
         scatter_labels=("x", "y"), align: bool = True, title: str | None = None,
         width: int = 720, height: int = 480, frame_ms: int = 80) -> View:
    """Build an interactive 3D view of an ensemble.

    The page has a frame slider and play button. Give ``values`` (one number per frame, such
    as an RMSD) for a plot beneath the structure, or ``scatter`` (an array (n_frames, 2), such
    as two tICA coordinates) for a map; clicking a point shows that frame.

    ``color`` is ``"spectrum"``, ``"chain"``, ``"element"``, the name of an annotation on the
    ensemble, or an array with one number per atom or per residue (for example RMSF or a
    predictor's confidence). ``style`` is ``"cartoon"``, ``"stick"``, ``"sphere"`` or ``"line"``.

    Long or large ensembles are thinned: at most ``max_frames`` evenly spaced frames, and fewer
    if needed to keep the page small. ``frames`` picks exact frames instead. Frames are fitted
    onto the first (``align``) so the molecule does not tumble.
    """
    if style not in STYLES:
        raise ViewError(f"style must be one of {STYLES}, got {style!r}")
    if ens.n_frames == 0:
        raise ViewError("the ensemble has no frames")
    if values is not None and scatter is not None:
        raise ViewError("give either values (a plot over frames) or scatter (a 2D map), not both")
    if max_frames < 1:
        raise ViewError("max_frames must be at least 1")
    total = ens.n_frames
    atom_idx = None
    if selection is not None:
        atom_idx = ens.topology.select(selection)
        if len(atom_idx) == 0:
            raise ViewError(f"the selection {selection!r} matches no atoms")
    n_atoms = ens.n_atoms if atom_idx is None else len(atom_idx)

    if frames is None:
        budget = max(1, min(max_frames, MAX_ATOM_FRAMES // max(n_atoms, 1)))
        picked = (np.arange(total) if total <= budget
                  else np.unique(np.linspace(0, total - 1, budget).round().astype(int)))
    else:
        picked = np.asarray(frames, dtype=np.int64).reshape(-1)
        if len(picked) == 0:
            raise ViewError("frames is empty")
        if picked.min() < -total or picked.max() >= total:
            raise ViewError(f"frames must be between 0 and {total - 1}")
        picked = np.where(picked < 0, picked + total, picked)
        if len(picked) * n_atoms > MAX_ATOM_FRAMES:
            raise ViewError(f"{len(picked)} frames of {n_atoms} atoms is too much for one page; "
                            f"pick at most {MAX_ATOM_FRAMES // n_atoms} frames or a selection")

    def per_frame(data, what, width_=None):
        arr = np.asarray(data, dtype=np.float64)
        want = (total,) if width_ is None else (total, width_)
        if arr.shape != want:
            raise ViewError(f"{what} must have shape {want} (one row per frame), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ViewError(f"{what} contains NaN or infinite values")
        return arr[picked]

    plot = None
    if values is not None:
        y = per_frame(values, "values")
        x = (np.asarray(ens.time)[picked] if ens.time is not None else picked + 1.0)
        plot = {"kind": "series", "x": x.tolist(), "y": y.tolist(), "ylabel": str(value_label),
                "xlabel": "time (ps)" if ens.time is not None else "frame"}
        if len(np.unique(ens.members[picked])) > 1 or (len(x) > 1 and np.any(np.diff(x) <= 0)):
            plot["x"] = (np.arange(len(picked)) + 1.0).tolist()      # several runs: plot by order
            plot["xlabel"] = "frame shown"
    elif scatter is not None:
        xy = per_frame(scatter, "scatter", 2)
        plot = {"kind": "scatter", "x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(),
                "xlabel": str(scatter_labels[0]), "ylabel": str(scatter_labels[1])}

    shown = ens[picked]
    if atom_idx is not None:
        shown = shown.atom_slice(atom_idx)
    top = shown.topology
    if align and shown.n_frames > 1 and shown.n_atoms >= 3:
        ca = top.select("name CA")
        shown = shown.copy() if shown is ens else shown
        shown.superpose(shown, 0, atom_indices=ca if len(ca) >= 3 else None)
    shown.center_coordinates()

    has_backbone = len(top.select("name CA")) >= 4
    if style == "auto":
        style = "cartoon" if has_backbone else "stick"
    if style == "cartoon" and not has_backbone:
        raise ViewError("cartoon needs a protein or nucleic acid backbone; use style='stick'")

    bfactors, color_spec = None, None
    if isinstance(color, str) and color in COLORS:
        kind = color if color != "auto" else ("spectrum" if style == "cartoon" else "element")
        color_spec = {"kind": kind}
    else:
        if isinstance(color, str):
            if color not in ens.annotations:
                known = ", ".join(sorted(ens.annotations)) or "none"
                raise ViewError(f"color {color!r} is not 'spectrum', 'chain', 'element' or an "
                                f"annotation of this ensemble (annotations: {known})")
            raw, name = ens.annotations[color], f"annotation {color!r}"
        else:
            raw, name = color, "color"
        full = _per_atom(ens, raw, name)
        vals = full if atom_idx is None else full[atom_idx]
        lo, hi = (float(vals.min()), float(vals.max())) if color_range is None else map(float, color_range)
        if hi <= lo:
            hi = lo + 1.0
        # The PDB temperature-factor column holds two decimals in a narrow range: rescale to 0-100.
        bfactors = np.clip((vals - lo) / (hi - lo), 0.0, 1.0) * 100.0
        color_spec = {"kind": "values", "min": 0.0, "max": 100.0, "gradient": gradient,
                      "range": [lo, hi]}

    data = {
        "pdb": _pdb_text(shown, bfactors), "nFrames": int(shown.n_frames),
        "totalFrames": int(total), "frameIndex": [int(i) for i in picked],
        "time": None if ens.time is None else [float(t) for t in np.asarray(ens.time)[picked]],
        "style": style, "color": color_spec, "plot": plot, "frameMs": int(frame_ms),
        "showLigands": bool((~top.is_protein & ~top.is_water).any()),
    }
    title = title or f"{top.n_residues} residues, {shown.n_frames} of {total} frames"
    legend = ""
    if color_spec["kind"] == "values":
        lo, hi = color_spec["range"]
        css = {"roygb": "linear-gradient(90deg,#e03c31,#f5a623,#f8e71c,#3aa655,#2f6fb5)",
               "rwb": "linear-gradient(90deg,#e03c31,#ffffff,#2f6fb5)",
               "sinebow": "linear-gradient(90deg,#e03c31,#f8e71c,#3aa655,#2f6fb5,#9b51e0)"}.get(
                   gradient, "linear-gradient(90deg,#e03c31,#2f6fb5)")
        name = color if isinstance(color, str) else "colour"
        legend = (f'<div id="legend"><span>{_html.escape(str(name))}</span><span>{lo:.3g}</span>'
                  f'<i style="background:{css}"></i><span>{hi:.3g}</span></div>')
    page = _asset("page.html")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    doc = (page.replace("__TITLE__", _html.escape(title))
           .replace("__WIDTH__", str(int(width))).replace("__HEIGHT__", str(int(height)))
           .replace("__LEGEND__", legend)
           .replace("__LIBRARY__", _asset("vendor/3Dmol-min.js").replace("</script", "<\\/script"))
           .replace("__DATA__", payload)
           .replace("__SCRIPT__", _asset("page.js")))
    info = {"title": title, "frames_shown": int(shown.n_frames), "frames_total": int(total),
            "atoms_shown": int(shown.n_atoms), "style": style, "color": color_spec["kind"],
            "has_plot": plot is not None}
    return View(doc, int(width), int(height), info)
